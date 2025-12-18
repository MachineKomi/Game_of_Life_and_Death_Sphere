export type NeighborData = {
  n: number;
  totalCells: number;
  // For each cell, 4 neighbor indices in order [L,R,U,D]
  nbrs: Int32Array;
  // Instance rendering pose: position and normal per cell (for instancing)
  positions: Float32Array; // totalCells*3
  normals: Float32Array;   // totalCells*3
  faceUv: Float32Array;    // totalCells*2, uv per face in [-1,1] (center)
};

// Faces: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
function faceToDir(face: number, s: number, t: number): [number, number, number] {
  switch (face) {
    case 0: return [ 1, -t, -s ];
    case 1: return [ -1, -t,  s ];
    case 2: return [  s,  1,  t ];
    case 3: return [  s, -1, -t ];
    case 4: return [  s, -t,  1 ];
    case 5: return [ -s, -t, -1 ];
    default: return [1,0,0];
  }
}

function normalize(x: number, y: number, z: number): [number, number, number] {
  const d = Math.hypot(x, y, z) || 1;
  return [x/d, y/d, z/d];
}

function dirToFaceST(x: number, y: number, z: number): { face: number; s: number; t: number } {
  const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
  let face = 0;
  if (ax >= ay && ax >= az) face = x >= 0 ? 0 : 1;
  else if (ay >= ax && ay >= az) face = y >= 0 ? 2 : 3;
  else face = z >= 0 ? 4 : 5;

  const k = Math.max(ax, ay, az) || 1;
  let s = 0, t = 0;
  switch (face) {
    case 0: // +X: (1, -t, -s)
      s = -z / k;
      t = -y / k;
      break;
    case 1: // -X: (-1, -t, s)
      s =  z / k;
      t = -y / k;
      break;
    case 2: // +Y: (s, 1, t)
      s =  x / k;
      t =  z / k;
      break;
    case 3: // -Y: (s, -1, -t)
      s =  x / k;
      t = -z / k;
      break;
    case 4: // +Z: (s, -t, 1)
      s =  x / k;
      t = -y / k;
      break;
    case 5: // -Z: (-s, -t, -1)
      s = -x / k;
      t = -y / k;
      break;
  }
  // clamp to [-1,1] just in case numeric drift
  s = Math.max(-1, Math.min(1, s));
  t = Math.max(-1, Math.min(1, t));
  return { face, s, t };
}

function stToUV(n: number, s: number, t: number): { u: number; v: number } {
  const fu = ((s + 1) * 0.5) * n;
  const fv = ((t + 1) * 0.5) * n;
  let u = Math.floor(fu);
  let v = Math.floor(fv);
  if (u < 0) u = 0;
  if (v < 0) v = 0;
  if (u > n - 1) u = n - 1;
  if (v > n - 1) v = n - 1;
  return { u, v };
}

export function idx(face: number, n: number, u: number, v: number): number {
  return face * n * n + v * n + u;
}

export function unidx(i: number, n: number): { face: number; u: number; v: number } {
  const per = n * n;
  const face = Math.floor(i / per);
  const r = i - face * per;
  const v = Math.floor(r / n);
  const u = r - v * n;
  return { face, u, v };
}

export function buildNeighbors(n: number): NeighborData {
  const totalCells = 6 * n * n;
  const nbrs = new Int32Array(totalCells * 4);
  const positions = new Float32Array(totalCells * 3);
  const normals = new Float32Array(totalCells * 3);
  const faceUv = new Float32Array(totalCells * 2);

  const ds = 2 / n; // step in s or t across one cell

  for (let face = 0; face < 6; face++) {
    for (let v = 0; v < n; v++) {
      for (let u = 0; u < n; u++) {
        const i = idx(face, n, u, v);
        const s = ((u + 0.5) / n) * 2 - 1;
        const t = ((v + 0.5) / n) * 2 - 1;

        // Pose for rendering: point on cube surface (not normalized)
        const [px, py, pz] = faceToDir(face, s, t);
        positions[i*3+0] = px;
        positions[i*3+1] = py;
        positions[i*3+2] = pz;

        // Normal is face normal (axis-aligned)
        let nx=0, ny=0, nz=0;
        if (face === 0) nx = 1;
        else if (face === 1) nx = -1;
        else if (face === 2) ny = 1;
        else if (face === 3) ny = -1;
        else if (face === 4) nz = 1;
        else nz = -1;
        normals[i*3+0]=nx; normals[i*3+1]=ny; normals[i*3+2]=nz;

        faceUv[i*2+0] = s;
        faceUv[i*2+1] = t;

        // neighbor via cube-map re-projection (handles seams)
        const dirs: Array<[number, number]> = [
          [s - ds, t], // L
          [s + ds, t], // R
          [s, t - ds], // U
          [s, t + ds], // D
        ];

        for (let k = 0; k < 4; k++) {
          const [s2, t2] = dirs[k];
          const [x, y, z] = normalize(...faceToDir(face, s2, t2));
          const f2 = dirToFaceST(x, y, z);
          const uv2 = stToUV(n, f2.s, f2.t);
          nbrs[i*4+k] = idx(f2.face, n, uv2.u, uv2.v);
        }
      }
    }
  }

  return { n, totalCells, nbrs, positions, normals, faceUv };
}
