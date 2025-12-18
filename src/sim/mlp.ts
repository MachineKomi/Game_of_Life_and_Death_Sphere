export type MLP = {
  inDim: number;
  hDim: number;
  // w1: hDim x inDim, b1: hDim
  w1: Float32Array;
  b1: Float32Array;
  // w2: 1 x hDim, b2: 1
  w2: Float32Array;
  b2: number;
};

export function makeMLP(inDim: number, hDim: number, rand: () => number): MLP {
  const w1 = new Float32Array(hDim * inDim);
  const b1 = new Float32Array(hDim);
  const w2 = new Float32Array(hDim);
  for (let i = 0; i < w1.length; i++) w1[i] = (rand() * 2 - 1) * 0.15;
  for (let i = 0; i < b1.length; i++) b1[i] = (rand() * 2 - 1) * 0.05;
  for (let i = 0; i < w2.length; i++) w2[i] = (rand() * 2 - 1) * 0.15;
  return { inDim, hDim, w1, b1, w2, b2: (rand() * 2 - 1) * 0.05 };
}

export function cloneMLP(m: MLP): MLP {
  return {
    inDim: m.inDim,
    hDim: m.hDim,
    w1: new Float32Array(m.w1),
    b1: new Float32Array(m.b1),
    w2: new Float32Array(m.w2),
    b2: m.b2,
  };
}

export function mutateMLP(m: MLP, sigma: number, randn: () => number): void {
  for (let i = 0; i < m.w1.length; i++) m.w1[i] += randn() * sigma;
  for (let i = 0; i < m.b1.length; i++) m.b1[i] += randn() * sigma;
  for (let i = 0; i < m.w2.length; i++) m.w2[i] += randn() * sigma;
  m.b2 += randn() * sigma;
}

function tanh(x: number): number {
  // stable enough for small nets
  const e2x = Math.exp(2 * x);
  return (e2x - 1) / (e2x + 1);
}

export function forward(m: MLP, x: Float32Array): number {
  const { inDim, hDim, w1, b1, w2 } = m;
  let out = m.b2;
  for (let h = 0; h < hDim; h++) {
    let s = b1[h];
    const base = h * inDim;
    for (let i = 0; i < inDim; i++) s += w1[base + i] * x[i];
    const a = tanh(s);
    out += w2[h] * a;
  }
  return out;
}
