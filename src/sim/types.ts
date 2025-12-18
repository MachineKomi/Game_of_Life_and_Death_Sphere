export type SimParams = {
  n: number;               // per face grid size
  species: number;         // 2..6
  candidatesPerSpecies: number;
  movesPerSpecies: number;
  allowSuicide: boolean;
  captureWeight: number;
  mutationSigma: number;
  shadowHorizon: number;
  shadowTrials: number;
  sendEvery: number;       // ticks between sending full board to UI
  seed: number;
};

export type SimStats = {
  tick: number;
  gen: number;
  stones: number[];
  captures: number[];
  lastDelta: number[];
  evals: number[];
};

export type WorkerToUI =
  | { type: "init"; totalCells: number; instancePose: { positions: Float32Array; normals: Float32Array; faceUv: Float32Array; } }
  | { type: "frame"; board: Uint8Array; stats: SimStats }
  | { type: "stats"; stats: SimStats }
  | { type: "log"; message: string };

export type UIToWorker =
  | { type: "start" }
  | { type: "pause" }
  | { type: "step"; steps?: number }
  | { type: "reset"; params: SimParams }
  | { type: "setParams"; params: Partial<SimParams> }
  | { type: "requestFrame" };
