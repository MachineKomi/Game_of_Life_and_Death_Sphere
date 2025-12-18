import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { SimParams, SimStats, UIToWorker, WorkerToUI } from "./sim/types";

type Pose = { positions: Float32Array; normals: Float32Array; faceUv: Float32Array; totalCells: number };

const clampInt = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, Math.round(x)));

function makeDefaultParams(): SimParams {
  return {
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
}

function speciesShade(i: number, S: number): number {
  return (i + 1) / (S + 1);
}

function gray(shade: number): THREE.Color {
  const c = new THREE.Color();
  c.setRGB(shade, shade, shade);
  return c;
}

function boardToColors(board: Uint8Array, S: number): Float32Array {
  // instanceColor is RGB per instance
  const colors = new Float32Array(board.length * 3);
  for (let i = 0; i < board.length; i++) {
    const v = board[i];
    if (v === 0) {
      // empty: very light tile with slight variation
      const shade = 0.97;
      colors[i*3+0] = shade;
      colors[i*3+1] = shade;
      colors[i*3+2] = shade;
    } else {
      const s = speciesShade(v - 1, S);
      // pull away from pure white for contrast
      const shade = 0.08 + 0.86 * s;
      colors[i*3+0] = shade;
      colors[i*3+1] = shade;
      colors[i*3+2] = shade;
    }
  }
  return colors;
}

function InstancedBoard(props: {
  pose: Pose;
  board: Uint8Array;
  species: number;
  showGrid: boolean;
  autoRotate: boolean;
}) {
  const { pose, board, species, showGrid, autoRotate } = props;
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const lineRef = useRef<THREE.LineSegments>(null);

  const colors = useMemo(() => boardToColors(board, species), [board, species]);

  // build instance transforms once per pose
  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    const geom = mesh.geometry as THREE.BoxGeometry;
    void geom;

    const tempObj = new THREE.Object3D();
    const normal = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);

    const tileScale = 2 / (Math.sqrt(pose.totalCells / 6)); // roughly based on N, not exact
    // We'll calculate exact N from totalCells = 6*N*N
    const n = Math.round(Math.sqrt(pose.totalCells / 6));
    const tile = 2 / n;
    const thickness = Math.max(0.03, tile * 0.22);

    for (let i = 0; i < pose.totalCells; i++) {
      const px = pose.positions[i*3+0];
      const py = pose.positions[i*3+1];
      const pz = pose.positions[i*3+2];
      normal.set(pose.normals[i*3+0], pose.normals[i*3+1], pose.normals[i*3+2]);

      tempObj.position.set(px, py, pz);
      // orient so local +Z roughly points along normal
      tempObj.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
      tempObj.scale.set(tile * 0.98, tile * 0.98, thickness);

      tempObj.updateMatrix();
      mesh.setMatrixAt(i, tempObj.matrix);
    }

    mesh.instanceMatrix.needsUpdate = true;
  }, [pose]);

  // update colors on changes
  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    const col = new THREE.InstancedBufferAttribute(colors, 3);
    mesh.instanceColor = col;
    col.needsUpdate = true;
  }, [colors]);

  // optional subtle rotation for visual interest
  useFrame((state, delta) => {
    const m = meshRef.current;
    if (!m) return;
    if (autoRotate) {
      m.rotation.y += delta * 0.12;
      m.rotation.x += delta * 0.05;
    }
  });

  const grid = useMemo(() => {
    // Simple cube wireframe, not per-cell grid (keeps it light)
    const g = new THREE.BoxGeometry(2.02, 2.02, 2.02);
    const e = new THREE.EdgesGeometry(g);
    return e;
  }, []);

  return (
    <>
      <instancedMesh ref={meshRef} args={[undefined as any, undefined as any, pose.totalCells]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial vertexColors />
      </instancedMesh>
      {showGrid && (
        <lineSegments ref={lineRef} geometry={grid}>
          <lineBasicMaterial color={"#94a3b8"} transparent opacity={0.35} />
        </lineSegments>
      )}
    </>
  );
}

export default function App() {
  const workerRef = useRef<Worker | null>(null);

  const [pose, setPose] = useState<Pose | null>(null);
  const [params, setParams] = useState<SimParams>(() => makeDefaultParams());
  const [running, setRunning] = useState(false);

  const [board, setBoard] = useState<Uint8Array>(() => new Uint8Array(6 * params.n * params.n));
  const [stats, setStats] = useState<SimStats>(() => ({
    tick: 0, gen: 0,
    stones: new Array(params.species).fill(0),
    captures: new Array(params.species).fill(0),
    lastDelta: new Array(params.species).fill(0),
    evals: new Array(params.species).fill(0),
  }));

  const post = (msg: UIToWorker) => workerRef.current?.postMessage(msg);

  useEffect(() => {
    const w = new Worker(new URL("./sim/sim.worker.ts", import.meta.url), { type: "module" });
    workerRef.current = w;

    w.onmessage = (ev: MessageEvent<WorkerToUI>) => {
      const msg = ev.data;
      if (msg.type === "init") {
        setPose({
          totalCells: msg.totalCells,
          positions: msg.instancePose.positions,
          normals: msg.instancePose.normals,
          faceUv: msg.instancePose.faceUv
        });
      } else if (msg.type === "frame") {
        setBoard(msg.board);
        setStats(msg.stats);
      } else if (msg.type === "stats") {
        setStats(msg.stats);
      }
    };

    // initial frame request
    post({ type: "requestFrame" });

    return () => { w.terminate(); workerRef.current = null; };
  }, []);

  const legend = useMemo(() => {
    const items = [];
    for (let i = 0; i < params.species; i++) {
      const shade = 0.08 + 0.86 * speciesShade(i, params.species);
      items.push({ i, shade });
    }
    return items;
  }, [params.species]);

  const reset = () => {
    setRunning(false);
    post({ type: "reset", params });
    post({ type: "requestFrame" });
  };

  const startPause = () => {
    if (!running) {
      setRunning(true);
      post({ type: "start" });
    } else {
      setRunning(false);
      post({ type: "pause" });
    }
  };

  const stepOnce = () => {
    setRunning(false);
    post({ type: "step", steps: 1 });
  };

  const setParam = <K extends keyof SimParams>(key: K, value: SimParams[K]) => {
    const next = { ...params, [key]: value };
    setParams(next);
    post({ type: "setParams", params: { [key]: value } as any });
  };

  const [showGrid, setShowGrid] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);

  return (
    <div className="app">
      <div className="panel">
        <div className="panelHeader">
          <div>
            <div className="title">Go-Life Sphere (cube surface)</div>
            <div className="subtitle">Simultaneous Go-like capture dynamics + online neuroevolution</div>
          </div>
          <div className="pill">tick {stats.tick} | gen {stats.gen}</div>
        </div>

        <div className="panelBody">
          <div className="btnRow">
            <button className={running ? "" : "primary"} onClick={startPause}>{running ? "Pause" : "Start"}</button>
            <button onClick={stepOnce}>Step</button>
            <button className="danger" onClick={reset}>Reset</button>
          </div>

          <div className="hr" />

          <div className="row">
            <label>Grid N (per face)</label>
            <input
              type="range"
              min={16}
              max={64}
              step={1}
              value={params.n}
              onChange={(e) => setParam("n", clampInt(Number(e.target.value), 16, 64))}
              onMouseUp={reset}
              onTouchEnd={reset}
            />
            <div className="value">{params.n}</div>
          </div>

          <div className="row">
            <label>Species</label>
            <input
              type="range"
              min={2}
              max={6}
              step={1}
              value={params.species}
              onChange={(e) => setParam("species", clampInt(Number(e.target.value), 2, 6))}
            />
            <div className="value">{params.species}</div>
          </div>

          <div className="row">
            <label>Candidates/species</label>
            <input
              type="range"
              min={40}
              max={600}
              step={10}
              value={params.candidatesPerSpecies}
              onChange={(e) => setParam("candidatesPerSpecies", clampInt(Number(e.target.value), 40, 600))}
            />
            <div className="value">{params.candidatesPerSpecies}</div>
          </div>

          <div className="row">
            <label>Moves/species/tick</label>
            <input
              type="range"
              min={3}
              max={60}
              step={1}
              value={params.movesPerSpecies}
              onChange={(e) => setParam("movesPerSpecies", clampInt(Number(e.target.value), 3, 60))}
            />
            <div className="value">{params.movesPerSpecies}</div>
          </div>

          <div className="row">
            <label>Capture weight (learning)</label>
            <input
              type="range"
              min={0}
              max={2}
              step={0.05}
              value={params.captureWeight}
              onChange={(e) => setParam("captureWeight", Number(e.target.value) as any)}
            />
            <div className="value">{params.captureWeight.toFixed(2)}</div>
          </div>

          <div className="row">
            <label>Mutation sigma</label>
            <input
              type="range"
              min={0.0}
              max={0.12}
              step={0.005}
              value={params.mutationSigma}
              onChange={(e) => setParam("mutationSigma", Number(e.target.value) as any)}
            />
            <div className="value">{params.mutationSigma.toFixed(3)}</div>
          </div>

          <div className="row">
            <label>Shadow horizon</label>
            <input
              type="range"
              min={4}
              max={30}
              step={1}
              value={params.shadowHorizon}
              onChange={(e) => setParam("shadowHorizon", clampInt(Number(e.target.value), 4, 30))}
            />
            <div className="value">{params.shadowHorizon}</div>
          </div>

          <div className="row">
            <label>Shadow trials</label>
            <input
              type="range"
              min={1}
              max={8}
              step={1}
              value={params.shadowTrials}
              onChange={(e) => setParam("shadowTrials", clampInt(Number(e.target.value), 1, 8))}
            />
            <div className="value">{params.shadowTrials}</div>
          </div>

          <div className="row">
            <label>Allow suicide</label>
            <input
              type="checkbox"
              checked={params.allowSuicide}
              onChange={(e) => setParam("allowSuicide", e.target.checked as any)}
            />
            <div className="value">{params.allowSuicide ? "yes" : "no"}</div>
          </div>

          <div className="row">
            <label>Send frames every N ticks</label>
            <input
              type="range"
              min={1}
              max={10}
              step={1}
              value={params.sendEvery}
              onChange={(e) => setParam("sendEvery", clampInt(Number(e.target.value), 1, 10))}
            />
            <div className="value">{params.sendEvery}</div>
          </div>

          <div className="row">
            <label>Show cube wireframe</label>
            <input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} />
            <div className="value">{showGrid ? "on" : "off"}</div>
          </div>

          <div className="row">
            <label>Auto rotate</label>
            <input type="checkbox" checked={autoRotate} onChange={(e) => setAutoRotate(e.target.checked)} />
            <div className="value">{autoRotate ? "on" : "off"}</div>
          </div>

          <div className="hr" />

          <div className="small">
            Notes:
            <ul>
              <li>Rules: place stones simultaneously; resolve conflicts by highest bid; remove all zero-liberty groups each tick.</li>
              <li>Learning: each species hill-climbs its policy via short shadow simulations from the live snapshot.</li>
              <li>Compute: small MLP, candidate sampling, worker loop keeps UI responsive.</li>
            </ul>
          </div>

          <div className="legend">
            {legend.map((it) => (
              <div className="legendItem" key={it.i}>
                <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <div className="swatch" style={{ background: `rgb(${Math.round(it.shade*255)},${Math.round(it.shade*255)},${Math.round(it.shade*255)})` }} />
                  <div>Species {it.i + 1}</div>
                </div>
                <div style={{ fontFamily: "var(--mono)" }}>{stats.stones[it.i] ?? 0}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="canvasWrap">
        <div className="hud">
          <div className="pill">cells {board.length}</div>
          <div className="pill">candidates {params.candidatesPerSpecies} x {params.species}</div>
          <div className="pill">moves {params.movesPerSpecies} x {params.species}</div>
        </div>

        <Canvas
          camera={{ position: [2.9, 2.0, 2.9], fov: 45, near: 0.1, far: 50 }}
          gl={{ antialias: true }}
        >
          <ambientLight intensity={0.75} />
          <directionalLight position={[3, 4, 2]} intensity={0.9} />
          <directionalLight position={[-3, -2, 4]} intensity={0.45} />

          {pose && (
            <InstancedBoard
              pose={pose}
              board={board}
              species={params.species}
              showGrid={showGrid}
              autoRotate={autoRotate}
            />
          )}

          <OrbitControls
            enableDamping
            dampingFactor={0.08}
            rotateSpeed={0.55}
            zoomSpeed={0.8}
            panSpeed={0.7}
          />
        </Canvas>
      </div>
    </div>
  );
}
