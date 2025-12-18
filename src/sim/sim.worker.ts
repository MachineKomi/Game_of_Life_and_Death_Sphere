/// <reference lib="webworker" />
import { buildNeighbors } from "./neighbors";
import { Engine } from "./engine";
import type { SimParams, UIToWorker, WorkerToUI } from "./types";

let nb = buildNeighbors(32);
let params: SimParams = {
  n: 32,
  species: 4,
  candidatesPerSpecies: 220,
  movesPerSpecies: 18,
  allowSuicide: false,
  captureWeight: 0.5,
  mutationSigma: 0.02,
  shadowHorizon: 10,
  shadowTrials: 3,
  sendEvery: 2,
  seed: 1337
};

let engine = new Engine(nb, params);
let running = false;

function post(msg: WorkerToUI, transfer?: Transferable[]) {
  (self as any).postMessage(msg, transfer ?? []);
}

function initPose() {
  post({
    type: "init",
    totalCells: nb.totalCells,
    instancePose: {
      positions: nb.positions,
      normals: nb.normals,
      faceUv: nb.faceUv
    }
  }, [nb.positions.buffer, nb.normals.buffer, nb.faceUv.buffer]);
}

initPose();

function sendFrame(force = false) {
  if (!force && (engine.tick % params.sendEvery !== 0)) {
    post({ type: "stats", stats: engine.stats });
    return;
  }
  // send board copy (transfer) to UI
  const b = new Uint8Array(engine.board);
  post({ type: "frame", board: b, stats: engine.stats }, [b.buffer]);
}

function loop() {
  if (!running) return;
  // Use a small fixed step count per turn to avoid monopolizing a core.
  const stepsPerLoop = 2;
  engine.step(stepsPerLoop);
  sendFrame(false);
  setTimeout(loop, 0);
}

self.onmessage = (ev: MessageEvent<UIToWorker>) => {
  const msg = ev.data;
  switch (msg.type) {
    case "start":
      if (!running) { running = true; loop(); }
      break;
    case "pause":
      running = false;
      break;
    case "step":
      running = false;
      engine.step(msg.steps ?? 1);
      sendFrame(true);
      break;
    case "reset":
      running = false;
      params = msg.params;
      nb = buildNeighbors(params.n);
      engine = new Engine(nb, params);
      initPose();
      sendFrame(true);
      break;
    case "setParams":
      params = { ...params, ...msg.params };
      engine.setParams(msg.params);
      break;
    case "requestFrame":
      sendFrame(true);
      break;
  }
};
