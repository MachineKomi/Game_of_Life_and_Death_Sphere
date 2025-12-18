# Go-Life Sphere (cube surface)

A lightweight "Game of Life"-style simulation where the world is the surface of a cube (6 faces, seam-safe neighbors) and the dynamics are Go-inspired: stones form groups, groups have liberties, and zero-liberty groups are removed (captured).

Multiple grayscale "species" compete to maximize coverage. Each species is driven by a small neural network policy that is improved online via low-cost neuroevolution (short-horizon shadow simulations + mutation hill-climb).

This repo is designed to run comfortably on a mid-spec laptop.

## What this is (and is not)

**Is:**
- A cellular-automaton-like world that uses Go concepts (groups, liberties, capture) as the core physics.
- Multi-player (2..6 species), simultaneous move proposals each tick.
- Online learning (small MLP per species, mutated and selected continuously).
- A light-mode UI and 3D view.

**Not:**
- Full Go rules (no ko rule, no komi, not sequential turns, no official territory scoring).
- KataGo itself (this only borrows broad inspiration: small policy net, local features, cheap search-like evaluation).

## Quick start

Requirements: Node.js 18+ (recommended)

```bash
npm install
npm run dev
```

Open the URL shown by Vite (usually http://localhost:5173).

## Controls

- Start/Pause: runs the simulation in a WebWorker.
- Step: single tick.
- Reset: resets board and policies (keeps the same seed unless you change it in code).

Performance knobs:
- Grid N (per face): 16..64. Total cells = 6*N*N.
- Candidates/species: number of candidate empty cells scored each tick per species.
- Moves/species/tick: placements attempted per tick per species (conflicts resolved by highest bid).
- Send frames every N ticks: reduce UI updates for higher N/candidates.

Learning knobs:
- Capture weight: reward term for removing opponents during shadow evaluation.
- Mutation sigma: weight noise scale per mutation.
- Shadow horizon/trials: how long and how many mutated candidates to test per evolution step.

## Simulation rules (current)

Each tick:
1. Each species samples `candidatesPerSpecies` empty cells (mostly frontier: empty adjacent to stones).
2. Each candidate is scored by a tiny MLP policy over simple local features.
3. Each species proposes `movesPerSpecies` highest-scoring placements.
4. Placements happen simultaneously; conflicts resolved by highest score + tiny jitter.
5. Capture sweep: any group with 0 liberties is removed (captured).

## Code layout

- `src/sim/neighbors.ts` - cube surface neighbor mapping via cube-map projection (seam safe).
- `src/sim/engine.ts` - simulation loop, move proposals, capture sweep, online evolution.
- `src/sim/mlp.ts` - tiny MLP implementation and mutation.
- `src/sim/sim.worker.ts` - worker wrapper (start/pause/step/reset).

## Roadmap ideas

If you continue in Codex:
- Add territory/area scoring (flood-fill empty regions per face with seam-safe adjacency).
- Replace hand-built features with a local patch + small conv net.
- Add value head and training from self-play rollouts (replay buffer + TD targets).
- Add optional ko-like constraints.
- Improve capture attribution and multi-player dynamics.

## License

MIT (see LICENSE).
