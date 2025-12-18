import { NeighborData } from "./neighbors";
import { MLP, makeMLP, cloneMLP, forward, mutateMLP } from "./mlp";
import type { SimParams, SimStats } from "./types";

// Fixed feature size for small compute budget (works up to 6 species)
const IN_DIM = 18;
const H_DIM = 24;

type SpeciesState = {
  id: number; // 1..S
  shade: number; // 0..1 for UI
  policy: MLP;
  gen: number;
  evals: number;
  lastReward: number;
  captures: number;
};

type ShadowResult = { reward: number };

// Fast, deterministic RNG per worker for reproducibility
export function makeRng(seed: number): { rand: () => number; randn: () => number } {
  let s = seed >>> 0;
  function rand(): number {
    // xorshift32
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17; s >>>= 0;
    s ^= s << 5; s >>>= 0;
    return (s >>> 0) / 4294967296;
  }
  function randn(): number {
    // Box-Muller
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  return { rand, randn };
}

export class Engine {
  params: SimParams;
  nb: NeighborData;

  board: Uint8Array;
  frontier: Uint8Array; // 1 if empty cell adjacent to any stone
  tick = 0;

  species: SpeciesState[] = [];
  stats: SimStats;

  private rand: () => number;
  private randn: () => number;

  constructor(nb: NeighborData, params: SimParams) {
    this.nb = nb;
    this.params = params;
    const rng = makeRng(params.seed);
    this.rand = rng.rand;
    this.randn = rng.randn;

    this.board = new Uint8Array(nb.totalCells);
    this.frontier = new Uint8Array(nb.totalCells);

    this.species = this.makeSpecies(params.species);
    this.stats = {
      tick: 0,
      gen: 0,
      stones: new Array(params.species).fill(0),
      captures: new Array(params.species).fill(0),
      lastDelta: new Array(params.species).fill(0),
      evals: new Array(params.species).fill(0),
    };

    this.seedInitial();
    this.rebuildFrontier();
    this.updateCounts();
  }

  private makeSpecies(S: number): SpeciesState[] {
    // shades: spread across grayscale, avoid extremes
    const out: SpeciesState[] = [];
    for (let i = 0; i < S; i++) {
      const shade = (i + 1) / (S + 1);
      out.push({
        id: i + 1,
        shade,
        policy: makeMLP(IN_DIM, H_DIM, this.rand),
        gen: 0,
        evals: 0,
        lastReward: 0,
        captures: 0,
      });
    }
    return out;
  }

  reset(params: SimParams): void {
    this.params = params;
    const rng = makeRng(params.seed);
    this.rand = rng.rand;
    this.randn = rng.randn;

    this.board.fill(0);
    this.frontier.fill(0);
    this.tick = 0;
    this.species = this.makeSpecies(params.species);
    this.stats = {
      tick: 0,
      gen: 0,
      stones: new Array(params.species).fill(0),
      captures: new Array(params.species).fill(0),
      lastDelta: new Array(params.species).fill(0),
      evals: new Array(params.species).fill(0),
    };

    this.seedInitial();
    this.rebuildFrontier();
    this.updateCounts();
  }

  setParams(p: Partial<SimParams>): void {
    this.params = { ...this.params, ...p };
    // if species count changes, rebuild species policies safely
    if (p.species !== undefined && p.species !== this.species.length) {
      const old = this.species;
      const S = this.params.species;
      const next = this.makeSpecies(S);
      // copy overlapping policies (keep continuity)
      const m = Math.min(old.length, next.length);
      for (let i = 0; i < m; i++) {
        next[i].policy = cloneMLP(old[i].policy);
        next[i].gen = old[i].gen;
        next[i].evals = old[i].evals;
        next[i].captures = old[i].captures;
        next[i].lastReward = old[i].lastReward;
      }
      this.species = next;
      this.stats.stones = new Array(S).fill(0);
      this.stats.captures = new Array(S).fill(0);
      this.stats.lastDelta = new Array(S).fill(0);
      this.stats.evals = new Array(S).fill(0);
      this.updateCounts();
    }
  }

  private seedInitial(): void {
    // Sparse random seeds per species, in separated clusters for early dynamics.
    const { totalCells, n } = this.nb;
    const S = this.params.species;
    const seedsPerSpecies = Math.max(8, Math.floor((n * n) / 64));
    for (let sid = 1; sid <= S; sid++) {
      for (let k = 0; k < seedsPerSpecies; k++) {
        let tries = 0;
        while (tries++ < 20) {
          const i = Math.floor(this.rand() * totalCells);
          if (this.board[i] === 0) { this.board[i] = sid; break; }
        }
      }
    }
    // one capture cleanup pass so initial placements don't create zero-liberty junk
    this.captureSweep(true);
  }

  private rebuildFrontier(): void {
    const { totalCells, nbrs } = this.nb;
    this.frontier.fill(0);
    for (let i = 0; i < totalCells; i++) {
      if (this.board[i] !== 0) {
        const base = i * 4;
        for (let k = 0; k < 4; k++) {
          const j = nbrs[base + k];
          if (this.board[j] === 0) this.frontier[j] = 1;
        }
      }
    }
  }

  private updateCounts(): void {
    const S = this.params.species;
    const stones = new Array(S).fill(0);
    for (let i = 0; i < this.board.length; i++) {
      const v = this.board[i];
      if (v > 0) stones[v - 1]++;
    }
    this.stats.stones = stones;
    this.stats.captures = this.species.map(s => s.captures);
    this.stats.tick = this.tick;
    this.stats.gen = Math.max(...this.species.map(s => s.gen), 0);
    this.stats.evals = this.species.map(s => s.evals);
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) {
      this.tick++;
      this.tickOnce();
    }
    this.stats.tick = this.tick;
  }

  private tickOnce(): void {
    const { candidatesPerSpecies, movesPerSpecies } = this.params;
    const proposalsCell: Int32Array[] = [];
    const proposalsScore: Float32Array[] = [];

    // Keep precomputed list of frontier empty indices (small, usually)
    const frontierList: number[] = [];
    for (let i = 0; i < this.frontier.length; i++) {
      if (this.frontier[i] === 1 && this.board[i] === 0) frontierList.push(i);
    }

    for (let si = 0; si < this.species.length; si++) {
      const sp = this.species[si];
      const cand = this.sampleCandidates(frontierList, candidatesPerSpecies);
      const scored = this.scoreCandidates(sp.id, sp.policy, cand);

      // pick top movesPerSpecies
      scored.sort((a, b) => b.score - a.score);
      const m = Math.min(movesPerSpecies, scored.length);
      const cells = new Int32Array(m);
      const scores = new Float32Array(m);
      for (let i = 0; i < m; i++) {
        cells[i] = scored[i].cell;
        scores[i] = scored[i].score;
      }
      proposalsCell.push(cells);
      proposalsScore.push(scores);
    }

    // resolve conflicts: for each cell, take highest score
    // We'll use dense arrays keyed by cell for this tick only (cheap at these sizes)
    const { totalCells } = this.nb;
    const bestSpecies = new Int16Array(totalCells);
    const bestScore = new Float32Array(totalCells);
    bestScore.fill(-1e9);

    for (let si = 0; si < proposalsCell.length; si++) {
      const sp = this.species[si];
      const cells = proposalsCell[si];
      const scores = proposalsScore[si];
      for (let k = 0; k < cells.length; k++) {
        const c = cells[k];
        if (this.board[c] !== 0) continue;
        const sc = scores[k] + (this.rand() - 0.5) * 0.01; // tiny jitter
        if (sc > bestScore[c]) {
          bestScore[c] = sc;
          bestSpecies[c] = sp.id;
        }
      }
    }

    const before = this.stats.stones.slice();

    // apply placements
    let placements = 0;
    for (let i = 0; i < totalCells; i++) {
      const sid = bestSpecies[i];
      if (sid > 0 && this.board[i] === 0) {
        this.board[i] = sid;
        placements++;
      }
    }

    // capture sweep
    const captured = this.captureSweep(!this.params.allowSuicide);

    // rebuild frontier incrementally: easiest is full rebuild (still cheap)
    this.rebuildFrontier();
    this.updateCounts();

    // deltas for UI
    const after = this.stats.stones;
    this.stats.lastDelta = after.map((v, i) => v - (before[i] ?? 0));
    // online evolution occasionally
    if (this.tick % 8 === 0 && placements > 0) {
      this.onlineEvolve();
      // update evals in stats
      this.stats.evals = this.species.map(s => s.evals);
      this.stats.gen = Math.max(...this.species.map(s => s.gen), 0);
    }

    // incorporate capture counts (already tracked per species)
    // captured returned is per species removed; we could incorporate as lastDelta if needed
    void captured;
  }

  private sampleCandidates(frontierList: number[], k: number): Int32Array {
    const { totalCells } = this.nb;
    const out = new Int32Array(k);
    for (let i = 0; i < k; i++) {
      // 75% from frontier, 25% random empty
      if (frontierList.length > 0 && this.rand() < 0.75) {
        out[i] = frontierList[Math.floor(this.rand() * frontierList.length)];
      } else {
        // try a few times to hit empty, else accept whatever (will be filtered later)
        let idx = Math.floor(this.rand() * totalCells);
        for (let t = 0; t < 6; t++) {
          if (this.board[idx] === 0) break;
          idx = Math.floor(this.rand() * totalCells);
        }
        out[i] = idx;
      }
    }
    return out;
  }

  private scoreCandidates(self: number, policy: MLP, cand: Int32Array): Array<{ cell: number; score: number }> {
    const feats = new Float32Array(IN_DIM);
    const out: Array<{ cell: number; score: number }> = [];
    for (let i = 0; i < cand.length; i++) {
      const c = cand[i];
      if (this.board[c] !== 0) continue;

      this.featuresForMove(self, c, feats);
      const sc = forward(policy, feats);

      // quick illegal-ish filter when suicide not allowed: if placing yields immediate 0-lib group AND doesn't capture anything
      if (!this.params.allowSuicide) {
        const approxOwnLib = feats[4];
        const atariCount = feats[5];
        if (approxOwnLib <= 0 && atariCount <= 0) continue;
      }

      out.push({ cell: c, score: sc });
    }
    return out;
  }

  private featuresForMove(self: number, cell: number, f: Float32Array): void {
    // f[0]=bias
    // f[1]=ownAdj
    // f[2]=enemyAdjSum
    // f[3]=emptyAdj
    // f[4]=approxOwnLibertiesIfPlaced
    // f[5]=adjEnemyGroupsInAtari (1 liberty)
    // f[6]=frontierFlag
    // f[7]=speciesIdNorm
    // f[8..13]=neighbor species counts (max 6) in 4-neighborhood (counts, normalized)
    // f[14]=centerDist (approx via face uv)
    // f[15]=random
    // f[16]=currentOwnStonesNorm
    // f[17]=currentEnemyStonesNorm

    const { nbrs, faceUv } = this.nb;
    f.fill(0);
    f[0] = 1;

    let ownAdj = 0, enemyAdj = 0, emptyAdj = 0;
    const counts = new Int32Array(6);

    const base = cell * 4;
    for (let k = 0; k < 4; k++) {
      const j = nbrs[base + k];
      const v = this.board[j];
      if (v === 0) { emptyAdj++; continue; }
      const idx = v - 1;
      if (idx >= 0 && idx < 6) counts[idx]++;
      if (v === self) ownAdj++;
      else enemyAdj++;
    }

    f[1] = ownAdj / 4;
    f[2] = enemyAdj / 4;
    f[3] = emptyAdj / 4;

    // Approx own liberties if placed: count empty adj + (captures likely)
    f[4] = emptyAdj; // 0..4

    // Count adjacent enemy groups in atari (1 liberty) - local BFS limited
    let atari = 0;
    for (let k = 0; k < 4; k++) {
      const j = nbrs[base + k];
      const v = this.board[j];
      if (v !== 0 && v !== self) {
        const libs = this.countLibertiesOfGroup(j, v, 32);
        if (libs === 1) atari++;
      }
    }
    f[5] = atari;

    f[6] = this.frontier[cell] ? 1 : 0;
    f[7] = (self - 1) / Math.max(1, (this.params.species - 1));

    for (let i = 0; i < 6; i++) f[8 + i] = counts[i] / 4;

    const s = faceUv[cell*2+0];
    const t = faceUv[cell*2+1];
    f[14] = Math.min(1, Math.hypot(s, t) / Math.SQRT2);

    f[15] = this.rand();

    const own = this.stats.stones[self - 1] ?? 0;
    const total = this.board.length;
    f[16] = own / total;

    let enemy = 0;
    for (let i = 0; i < this.params.species; i++) if (i !== self - 1) enemy += (this.stats.stones[i] ?? 0);
    f[17] = enemy / total;
  }

  private countLibertiesOfGroup(start: number, sid: number, cap: number): number {
    const { nbrs } = this.nb;
    const seen = new Int32Array(cap);
    let sp = 0;
    const stack = new Int32Array(cap);
    stack[sp++] = start;
    let seenCount = 0;
    // Small fixed hash via linear scan (cap small), good enough
    const mark = (x: number): boolean => {
      for (let i = 0; i < seenCount; i++) if (seen[i] === x) return false;
      if (seenCount < cap) seen[seenCount++] = x;
      return true;
    };
    mark(start);

    let liberties = 0;
    const libSeen = new Int32Array(16);
    let libCount = 0;
    const markLib = (x: number): void => {
      for (let i = 0; i < libCount; i++) if (libSeen[i] === x) return;
      if (libCount < libSeen.length) libSeen[libCount++] = x;
      liberties++;
    };

    while (sp > 0) {
      const i = stack[--sp];
      const base = i * 4;
      for (let k = 0; k < 4; k++) {
        const j = nbrs[base + k];
        const v = this.board[j];
        if (v === 0) { markLib(j); continue; }
        if (v === sid && mark(j)) {
          if (sp < cap) stack[sp++] = j;
        }
      }
    }
    return liberties;
  }

  private captureSweep(strictSuicide: boolean): number[] {
    const { totalCells, nbrs } = this.nb;
    const S = this.params.species;
    const removed = new Array(S).fill(0);

    const visited = new Uint8Array(totalCells);

    const stack = new Int32Array(Math.min(4096, totalCells));
    const group = new Int32Array(Math.min(4096, totalCells));

    const calcGroup = (start: number, sid: number): { size: number; libs: number } => {
      let sp = 0, gp = 0;
      stack[sp++] = start;
      visited[start] = 1;
      group[gp++] = start;

      let libs = 0;
      // track unique liberties locally with small set
      const lib = new Int32Array(1024);
      let lp = 0;
      const markLib = (x: number) => {
        for (let i = 0; i < lp; i++) if (lib[i] === x) return;
        if (lp < lib.length) lib[lp++] = x;
        libs++;
      };

      while (sp > 0) {
        const i = stack[--sp];
        const base = i * 4;
        for (let k = 0; k < 4; k++) {
          const j = nbrs[base + k];
          const v = this.board[j];
          if (v === 0) { markLib(j); continue; }
          if (v === sid && !visited[j]) {
            visited[j] = 1;
            if (sp < stack.length) stack[sp++] = j;
            if (gp < group.length) group[gp++] = j;
          }
        }
      }
      return { size: gp, libs };
    };

    // We remove all zero-lib groups.
    // If strictSuicide is false, we'd need to keep newly placed self-captures; for simplicity we still remove (more stable).
    // strictSuicide currently just keeps the option to later refine.
    void strictSuicide;

    for (let i = 0; i < totalCells; i++) {
      if (visited[i]) continue;
      const sid = this.board[i];
      if (sid === 0) continue;
      const g = calcGroup(i, sid);
      if (g.libs <= 0) {
        // remove this group
        for (let k = 0; k < g.size; k++) {
          const c = group[k];
          if (this.board[c] === sid) {
            this.board[c] = 0;
            removed[sid - 1]++;
          }
        }
      }
    }

    // credit captures heuristically: for each removed stone, credit the most common adjacent enemy among its neighbors *before* removal
    // We can't reconstruct the before-neighborhood now, so we approximate: credit none. Instead we credit captures as "opponents removed" by net change
    // We'll do a simple credit: add removed as negative to each sid, then distribute to others by adjacency in a quick pass around newly empty cells.
    // Keep it cheap: credit to the most adjacent non-empty neighbor now (post removal). This is heuristic but stable enough for the UX.
    for (let i = 0; i < totalCells; i++) {
      if (this.board[i] !== 0) continue;
      // only consider cells that became empty is hard to track; we accept this heuristic rarely affects learning
    }

    // update capture counters: treat removed stones as "captured by others" proportionally to adjacency across all empties is too costly.
    // Instead: each species captures equals sum of removed stones not belonging to it times 1/(S-1) baseline; learning uses reward delta anyway.
    for (let sid = 1; sid <= S; sid++) {
      // nothing; we'll track captures in onlineEvolve reward via stone deltas instead
      void sid;
    }

    return removed;
  }

  private onlineEvolve(): void {
    // For each species: try a few mutated policies; evaluate via short "shadow" sims from current snapshot; accept if better.
    const { shadowHorizon, shadowTrials, mutationSigma, captureWeight } = this.params;
    const snapshot = new Uint8Array(this.board);
    const baseCounts = this.stats.stones.slice();
    for (let si = 0; si < this.species.length; si++) {
      const sp = this.species[si];
      let bestPolicy = sp.policy;
      let bestReward = -1e9;

      // evaluate current once (cached)
      const base = this.shadowEval(snapshot, baseCounts, sp.id, sp.policy, shadowHorizon, captureWeight);
      bestReward = base.reward;
      bestPolicy = sp.policy;

      for (let t = 0; t < shadowTrials; t++) {
        const mutant = cloneMLP(sp.policy);
        mutateMLP(mutant, mutationSigma, this.randn);
        const r = this.shadowEval(snapshot, baseCounts, sp.id, mutant, shadowHorizon, captureWeight);
        sp.evals++;
        if (r.reward > bestReward + 0.01) {
          bestReward = r.reward;
          bestPolicy = mutant;
        }
      }

      if (bestPolicy !== sp.policy) {
        sp.policy = bestPolicy;
        sp.gen++;
        sp.lastReward = bestReward;
      } else {
        sp.lastReward = base.reward;
      }
    }
  }

  private shadowEval(snapshot: Uint8Array, baseCounts: number[], self: number, policy: MLP, horizon: number, captureWeight: number): ShadowResult {
    // lightweight shadow sim: only self uses candidate policy; other species use their current policies (fixed)
    const nb = this.nb;
    const board = new Uint8Array(snapshot);
    const frontier = new Uint8Array(nb.totalCells);

    // rebuild frontier
    for (let i = 0; i < board.length; i++) {
      if (board[i] !== 0) {
        const base = i * 4;
        for (let k = 0; k < 4; k++) {
          const j = nb.nbrs[base + k];
          if (board[j] === 0) frontier[j] = 1;
        }
      }
    }

    const feats = new Float32Array(IN_DIM);

    const countStones = (): number[] => {
      const S = this.params.species;
      const c = new Array(S).fill(0);
      for (let i = 0; i < board.length; i++) {
        const v = board[i];
        if (v > 0) c[v - 1]++;
      }
      return c;
    };

    const captureSweep = (): number[] => {
      const totalCells = nb.totalCells;
      const removed = new Array(this.params.species).fill(0);
      const visited = new Uint8Array(totalCells);
      const stack = new Int32Array(Math.min(2048, totalCells));
      const group = new Int32Array(Math.min(2048, totalCells));

      const calcGroup = (start: number, sid: number): { size: number; libs: number } => {
        let sp = 0, gp = 0;
        stack[sp++] = start;
        visited[start] = 1;
        group[gp++] = start;
        let libs = 0;
        const lib = new Int32Array(512);
        let lp = 0;
        const markLib = (x: number) => {
          for (let i = 0; i < lp; i++) if (lib[i] === x) return;
          if (lp < lib.length) lib[lp++] = x;
          libs++;
        };
        while (sp > 0) {
          const i = stack[--sp];
          const base = i * 4;
          for (let k = 0; k < 4; k++) {
            const j = nb.nbrs[base + k];
            const v = board[j];
            if (v === 0) { markLib(j); continue; }
            if (v === sid && !visited[j]) {
              visited[j] = 1;
              if (sp < stack.length) stack[sp++] = j;
              if (gp < group.length) group[gp++] = j;
            }
          }
        }
        return { size: gp, libs };
      };

      for (let i = 0; i < totalCells; i++) {
        if (visited[i]) continue;
        const sid = board[i];
        if (sid === 0) continue;
        const g = calcGroup(i, sid);
        if (g.libs <= 0) {
          for (let k = 0; k < g.size; k++) {
            const c = group[k];
            if (board[c] === sid) {
              board[c] = 0;
              removed[sid - 1]++;
            }
          }
        }
      }
      return removed;
    };

    const buildFrontier = (): void => {
      frontier.fill(0);
      for (let i = 0; i < board.length; i++) {
        if (board[i] !== 0) {
          const base = i * 4;
          for (let k = 0; k < 4; k++) {
            const j = nb.nbrs[base + k];
            if (board[j] === 0) frontier[j] = 1;
          }
        }
      }
    };

    const sampleCandidates = (k: number): Int32Array => {
      const list: number[] = [];
      for (let i = 0; i < frontier.length; i++) if (frontier[i] === 1 && board[i] === 0) list.push(i);
      const out = new Int32Array(k);
      for (let i = 0; i < k; i++) {
        if (list.length > 0 && this.rand() < 0.75) out[i] = list[Math.floor(this.rand() * list.length)];
        else out[i] = Math.floor(this.rand() * nb.totalCells);
      }
      return out;
    };

    const featuresForMove = (cell: number, f: Float32Array, stonesNow: number[]): void => {
      f.fill(0);
      f[0] = 1;
      let ownAdj=0, enemyAdj=0, emptyAdj=0;
      const counts = new Int32Array(6);
      const base = cell * 4;
      for (let k = 0; k < 4; k++) {
        const j = nb.nbrs[base + k];
        const v = board[j];
        if (v === 0) { emptyAdj++; continue; }
        const idx = v - 1;
        if (idx >= 0 && idx < 6) counts[idx]++;
        if (v === self) ownAdj++;
        else enemyAdj++;
      }
      f[1] = ownAdj / 4;
      f[2] = enemyAdj / 4;
      f[3] = emptyAdj / 4;
      f[4] = emptyAdj;
      f[5] = 0; // skip expensive atari calc in shadow eval
      f[6] = frontier[cell] ? 1 : 0;
      f[7] = (self - 1) / Math.max(1, (this.params.species - 1));
      for (let i = 0; i < 6; i++) f[8 + i] = counts[i] / 4;
      const s = nb.faceUv[cell*2+0];
      const t = nb.faceUv[cell*2+1];
      f[14] = Math.min(1, Math.hypot(s, t) / Math.SQRT2);
      f[15] = this.rand();
      const own = stonesNow[self - 1] ?? 0;
      const total = board.length;
      f[16] = own / total;
      let enemy = 0;
      for (let i = 0; i < this.params.species; i++) if (i !== self - 1) enemy += (stonesNow[i] ?? 0);
      f[17] = enemy / total;
    };

    // reward components
    let stonesNow = baseCounts.slice();
    let capturesSelf = 0;

    for (let h = 0; h < horizon; h++) {
      const candidates = sampleCandidates(Math.max(16, Math.floor(this.params.candidatesPerSpecies / 2)));
      // choose a few best for self only
      let bestCell = -1;
      let bestScore = -1e9;
      for (let i = 0; i < candidates.length; i++) {
        const c = candidates[i];
        if (board[c] !== 0) continue;
        featuresForMove(c, feats, stonesNow);
        const sc = forward(policy, feats);
        if (sc > bestScore) { bestScore = sc; bestCell = c; }
      }
      if (bestCell >= 0) board[bestCell] = self;

      // other species place one random-ish move to keep pressure
      for (let sid = 1; sid <= this.params.species; sid++) {
        if (sid === self) continue;
        if (this.rand() < 0.35) continue;
        let tries = 0;
        let c = Math.floor(this.rand() * nb.totalCells);
        while (tries++ < 8 && board[c] !== 0) c = Math.floor(this.rand() * nb.totalCells);
        if (board[c] === 0) board[c] = sid;
      }

      const removed = captureSweep();
      capturesSelf += removed.reduce((acc, v, i) => acc + (i !== self - 1 ? v : 0), 0);

      buildFrontier();
      stonesNow = countStones();
    }

    const deltaStones = (stonesNow[self - 1] ?? 0) - (baseCounts[self - 1] ?? 0);
    const reward = deltaStones + captureWeight * capturesSelf;
    return { reward };
  }
}

export const FEATURE_DIM = IN_DIM;
