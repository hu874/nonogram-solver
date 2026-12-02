// Nonogram solver: exact line solving (forward/backward DP), propagation,
// loopy belief propagation over the row/column factors (weighted counting
// DP for line marginals), probing of the most biased cells, and depth-first
// search guided by the beliefs. Deterministic: every cut-off is counted in
// work units, never in wall-clock time, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2; // unknown, filled, empty

// ---------- puzzle parsing ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// ---------- exact line solver (boolean DP) ----------
const MAXL = 128, MAXK = 64;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const emptyBefore = new Int32Array(MAXL + 1);
const filledBefore = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);

function solveLine(line, clue) {
  const L = line.length, k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    fwd[j * W1] = 0;
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return -1;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  bwd[k * W2 + L + 1] = 1;
  for (let j = k - 1; j >= 0; j--) {
    bwd[j * W2 + L] = 0;
    bwd[j * W2 + L + 1] = 0;
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let changed = 0, run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0, canEmp = canEmpty[c] === 1;
    if (!canFill && !canEmp) return -1;
    if (line[c] === U) {
      if (canFill && !canEmp) { line[c] = F; changed = 1; }
      else if (canEmp && !canFill) { line[c] = E; changed = 1; }
    }
  }
  return changed;
}

// ---------- propagation ----------
const lineBuf = new Int8Array(MAXL);

function propagate(p, grid, S, rowDirty, colDirty) {
  const { w, h, rows, cols } = p;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < w; x++) { lineBuf[x] = grid[y * w + x]; if (lineBuf[x] === U) unk++; }
      if (unk === 0) continue;
      if (++S.work > S.budget || ++S.gwork > S.gbudget) return 'stuck';
      const r = solveLine(lineBuf.subarray(0, w), rows[y]);
      if (r < 0) return 'contradiction';
      if (r > 0) {
        for (let x = 0; x < w; x++) {
          if (lineBuf[x] !== grid[y * w + x]) { grid[y * w + x] = lineBuf[x]; colDirty[x] = 1; more = true; }
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < h; y++) { lineBuf[y] = grid[y * w + x]; if (lineBuf[y] === U) unk++; }
      if (unk === 0) continue;
      if (++S.work > S.budget || ++S.gwork > S.gbudget) return 'stuck';
      const r = solveLine(lineBuf.subarray(0, h), cols[x]);
      if (r < 0) return 'contradiction';
      if (r > 0) {
        for (let y = 0; y < h; y++) {
          if (lineBuf[y] !== grid[y * w + x]) { grid[y * w + x] = lineBuf[y]; rowDirty[y] = 1; more = true; }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  // Fully known, but a line whose last cell a crossing line set was never
  // re-checked: verify every clue before calling it solved.
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// Whether a fully known grid satisfies every clue.
function verify(p, grid) {
  const { w, h, rows, cols } = p;
  const clueOf = (cells) => {
    const out = []; let run = 0;
    for (const c of cells) { if (c === F) run++; else if (run > 0) { out.push(run); run = 0; } }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++) {
    const row = [];
    for (let x = 0; x < w; x++) row.push(grid[y * w + x]);
    if (!same(clueOf(row), rows[y])) return false;
  }
  for (let x = 0; x < w; x++) {
    const col = [];
    for (let y = 0; y < h; y++) col.push(grid[y * w + x]);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

function allDirty(p) {
  return [new Uint8Array(p.h).fill(1), new Uint8Array(p.w).fill(1)];
}
function cellDirty(p, cell) {
  const rd = new Uint8Array(p.h), cd = new Uint8Array(p.w);
  rd[(cell / p.w) | 0] = 1; cd[cell % p.w] = 1;
  return [rd, cd];
}

// ---------- line marginals (weighted counting DP) ----------
// P(cell filled) within this line alone, with `prior` the per-cell filled
// probability from the perpendicular direction. Known cells override the
// prior. Returns -1 when no placement fits, else 1.
const mfwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const mbwd = new Float64Array((MAXK + 1) * (MAXL + 2));
const wf = new Float64Array(MAXL);
const we = new Float64Array(MAXL);

function lineMarginals(line, clue, prior, out) {
  const L = line.length, k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i < L; i++) {
    if (line[i] === F) { wf[i] = 1; we[i] = 0; }
    else if (line[i] === E) { wf[i] = 0; we[i] = 1; }
    else {
      const pr = prior[i] < 1e-3 ? 1e-3 : prior[i] > 1 - 1e-3 ? 1 - 1e-3 : prior[i];
      wf[i] = pr; we[i] = 1 - pr;
    }
  }
  const prodF = (a, b) => { let v = 1; for (let t = a; t < b; t++) v *= wf[t]; return v; };
  for (let i = 0; i <= L; i++) mfwd[i] = i === 0 ? 1 : mfwd[i - 1] * we[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    mfwd[j * W1] = 0;
    for (let i = 1; i <= L; i++) {
      let v = mfwd[j * W1 + i - 1] * we[i - 1];
      const s = i - len;
      if (s >= 0) {
        const pre = j === 1 ? mfwd[s] : (s >= 1 ? mfwd[(j - 1) * W1 + s - 1] * we[s - 1] : 0);
        v += pre * prodF(s, i);
      }
      mfwd[j * W1 + i] = v;
    }
  }
  const total = mfwd[k * W1 + L];
  if (!(total > 0)) return -1;
  for (let i = L; i >= 0; i--) mbwd[k * W2 + i] = i === L ? 1 : mbwd[k * W2 + i + 1] * we[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    mbwd[j * W2 + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = mbwd[j * W2 + i + 1] * we[i];
      const e = i + len;
      if (e <= L) {
        const suf = j === k - 1 ? mbwd[k * W2 + e] : (e < L ? mbwd[(j + 1) * W2 + e + 1] * we[e] : 0);
        v += suf * prodF(i, e);
      }
      mbwd[j * W2 + i] = v;
    }
  }
  const filledAcc = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const pre = j === 0 ? mfwd[s] : (s >= 1 ? mfwd[j * W1 + s - 1] * we[s - 1] : 0);
      if (pre === 0) continue;
      const e = s + len;
      const suf = j === k - 1 ? mbwd[k * W2 + e] : (e < L ? mbwd[(j + 1) * W2 + e + 1] * we[e] : 0);
      if (suf === 0) continue;
      const term = pre * suf * prodF(s, e);
      for (let c = s; c < e; c++) filledAcc[c] += term;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === F) { out[c] = 1; continue; }
    if (line[c] === E) { out[c] = 0; continue; }
    let empty = 0;
    for (let j = 0; j <= k; j++) empty += mfwd[j * W1 + c] * mbwd[j * W2 + c + 1];
    empty *= we[c]; // the fwd/bwd halves skip cell c itself: it is empty here
    out[c] = filledAcc[c] / (filledAcc[c] + empty);
  }
  return 1;
}

// ---------- loopy belief propagation ----------
// rowB/colB: per-cell P(filled) from the row / column factor (warm start,
// updated in place). comb: combined belief, written. Iterates row and
// column marginals with damping until stable or `rounds` runs out.
const priorBuf = new Float64Array(MAXL);
const lineOut = new Float64Array(MAXL);

function computeBeliefs(p, grid, rowB, colB, comb, rounds, S) {
  const { w, h, rows, cols } = p;
  const n = grid.length;
  const newR = new Float64Array(n);
  const newC = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (grid[i] === F) { rowB[i] = 1; colB[i] = 1; }
    else if (grid[i] === E) { rowB[i] = 0; colB[i] = 0; }
  }
  for (let r = 0; r < rounds; r++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) { lineBuf[x] = grid[y * w + x]; priorBuf[x] = colB[y * w + x]; }
      if (lineMarginals(lineBuf.subarray(0, w), rows[y], priorBuf, lineOut) < 0) return -1;
      S.work += 4; S.gwork += 4;
      for (let x = 0; x < w; x++) newR[y * w + x] = lineOut[x];
      if (S.work > S.budget || S.gwork > S.gbudget) return 0;
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) { lineBuf[y] = grid[y * w + x]; priorBuf[y] = newR[y * w + x]; }
      if (lineMarginals(lineBuf.subarray(0, h), cols[x], priorBuf, lineOut) < 0) return -1;
      S.work += 4; S.gwork += 4;
      for (let y = 0; y < h; y++) newC[y * w + x] = lineOut[y];
      if (S.work > S.budget || S.gwork > S.gbudget) return 0;
    }
    let maxCh = 0;
    for (let i = 0; i < n; i++) {
      if (grid[i] !== U) { rowB[i] = grid[i] === F ? 1 : 0; colB[i] = rowB[i]; continue; }
      const nr = 0.5 * rowB[i] + 0.5 * newR[i];
      const nc = 0.5 * colB[i] + 0.5 * newC[i];
      const d = Math.max(Math.abs(nr - rowB[i]), Math.abs(nc - colB[i]));
      if (d > maxCh) maxCh = d;
      rowB[i] = nr; colB[i] = nc;
    }
    if (maxCh < 0.002) break;
  }
  for (let i = 0; i < n; i++) {
    if (grid[i] === F) { comb[i] = 1; continue; }
    if (grid[i] === E) { comb[i] = 0; continue; }
    const a = rowB[i], b = colB[i];
    const ab = a * b, e = (1 - a) * (1 - b);
    comb[i] = ab / (ab + e);
  }
  return 1;
}

// ---------- probing of the most biased cells ----------
// Tries both values of the K most biased unknown cells. A value that
// contradicts proves the other; cells both trials agree on are proven
// too. Returns 'solved' | 'contradiction' | 'progress' | 'stuck'.
function probeTopK(p, grid, S, comb, K) {
  const n = grid.length;
  const order = [];
  for (let i = 0; i < n; i++) if (grid[i] === U) order.push(i);
  order.sort((a, b) => Math.abs(comb[b] - 0.5) - Math.abs(comb[a] - 0.5));
  for (const cell of order.slice(0, K)) {
    if (S.work > S.budget || S.gwork > S.gbudget) return 'stuck';
    const trials = [];
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      const [rd, cd] = cellDirty(p, cell);
      trials.push({ g, st: propagate(p, g, S, rd, cd) });
      if (trials.at(-1).st === 'solved') { grid.set(g); return 'solved'; }
    }
    const [a, b] = trials;
    if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
    if (a.st === 'contradiction') { grid.set(b.g); return 'progress'; }
    if (b.st === 'contradiction') { grid.set(a.g); return 'progress'; }
    let moved = false;
    for (let i = 0; i < n; i++) {
      if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; moved = true; }
    }
    if (moved) return 'progress';
  }
  return 'stuck';
}

// ---------- full probing (small puzzles) ----------
// Tries both values of every unknown cell, pass after pass: a value that
// contradicts proves the other, and cells both trials agree on are proven.
// On some puzzles this collapses the unknowns to a handful; on others it
// proves almost nothing, so it runs only for small puzzles (see driver).
function probeAll(p, grid, S) {
  const n = grid.length;
  for (let pass = 0; pass < 6; pass++) {
    let moved = false;
    for (let cell = 0; cell < n; cell++) {
      if (grid[cell] !== U) continue;
      if (S.work > S.budget || S.gwork > S.gbudget) return 'stuck';
      const trials = [];
      for (const v of [F, E]) {
        const g = grid.slice();
        g[cell] = v;
        const [rd, cd] = cellDirty(p, cell);
        trials.push({ g, st: propagate(p, g, S, rd, cd) });
        if (trials.at(-1).st === 'solved') { grid.set(g); return 'solved'; }
      }
      const [a, b] = trials;
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      if (a.st === 'contradiction') { grid.set(b.g); moved = true; }
      else if (b.st === 'contradiction') { grid.set(a.g); moved = true; }
      else {
        let agreed = false;
        for (let i = 0; i < n; i++) {
          if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; agreed = true; }
        }
        if (agreed) {
          moved = true;
          // The agreed cells can unlock more: propagate at once.
          const [rd2, cd2] = allDirty(p);
          const r = propagate(p, grid, S, rd2, cd2);
          if (r === 'solved') return 'solved';
          if (r === 'contradiction') return 'contradiction';
          if (S.work > S.budget || S.gwork > S.gbudget) return 'stuck';
        }
      }
      if (S.work > S.budget || S.gwork > S.gbudget) return 'stuck';
    }
    if (!moved) break;
    const [rd2, cd2] = allDirty(p);
    const r = propagate(p, grid, S, rd2, cd2);
    if (r === 'solved') return 'solved';
    if (r === 'contradiction') return 'contradiction';
    if (S.work > S.budget || S.gwork > S.gbudget) return 'stuck';
  }
  return 'stuck';
}

// ---------- search ----------
// Beliefs are expensive, so they are refreshed only every REFRESH levels
// (warm-started from the parent's) and the ranking is reused in between:
// a branch cell costs a propagation, not a belief propagation. Probing
// runs at refresh nodes only. Branching takes the most biased remaining
// unknown cell, likely value first; a wrong guess backtracks.
const REFRESH = 30;

function dfs(p, grid, S, depth, rd, cd, rowB, colB, comb) {
  const n = grid.length;
  let st = propagate(p, grid, S, rd, cd);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  if (S.work > S.budget || S.gwork > S.gbudget) return null;
  if (comb === null || depth % REFRESH === 0) {
    const rb = rowB.slice(), cb = colB.slice();
    const comb2 = new Float64Array(n);
    const br = computeBeliefs(p, grid, rb, cb, comb2, depth === 0 ? 12 : 3, S);
    if (br <= 0) return null; // contradiction, or budget spent inside beliefs
    comb = comb2; rowB = rb; colB = cb;
    const pr = probeTopK(p, grid, S, comb, 4);
    if (pr === 'solved') return grid;
    if (pr === 'contradiction') return null;
    if (pr === 'progress') {
      const [rd2, cd2] = allDirty(p);
      st = propagate(p, grid, S, rd2, cd2);
      if (st === 'solved') return grid;
      if (st === 'contradiction') return null;
      if (S.work > S.budget || S.gwork > S.gbudget) return null;
    }
  }
  // Branch on the most biased unknown cell, likely value first.
  let best = -1, bestBias = -1;
  for (let i = 0; i < n; i++) {
    if (grid[i] !== U) continue;
    const b = Math.abs(comb[i] - 0.5);
    if (b > bestBias) { bestBias = b; best = i; }
  }
  if (best < 0) return null;
  const first = comb[best] > 0.5 ? F : E;
  for (const v of [first, 3 - first]) {
    const g = grid.slice();
    g[best] = v;
    const [rd3, cd3] = cellDirty(p, best);
    const r = dfs(p, g, S, depth + 1, rd3, cd3, rowB, colB, comb);
    if (r) return r;
    if (S.work > S.budget || S.gwork > S.gbudget) return null;
  }
  return null;
}

function solvePuzzle(p, budget, G) {
  const S = { work: 0, budget, gwork: G.work, gbudget: G.budget };
  const grid = new Int8Array(p.w * p.h);
  const n = grid.length;
  const rowB = new Float64Array(n).fill(0.5);
  const colB = new Float64Array(n).fill(0.5);
  const [rd, cd] = allDirty(p);
  let st = propagate(p, grid, S, rd, cd);
  let solved = st === 'solved' ? grid : null;
  // Full probing collapses some small puzzles to a handful of unknowns.
  if (!solved && st !== 'contradiction' && n <= 2500) {
    const pr = probeAll(p, grid, S);
    if (pr === 'solved') solved = grid;
    else if (pr !== 'contradiction') {
      const [rd2, cd2] = allDirty(p);
      st = propagate(p, grid, S, rd2, cd2);
      if (st === 'solved') solved = grid;
    }
  }
  if (!solved && st !== 'contradiction' && S.work <= S.budget && S.gwork <= S.gbudget) {
    const [rd3, cd3] = allDirty(p);
    solved = dfs(p, grid, S, 0, rd3, cd3, rowB, colB, null);
  }
  G.work = S.gwork;
  return { grid: solved ?? grid, solved: !!solved, work: S.work };
}

// ---------- driver ----------
// Work budgets per puzzle, scaled by size, plus one global cap so the
// whole set stays inside the 60 s wall. Budgets are in work units, so
// the program is deterministic.
function budgetFor(p) {
  const cells = p.w * p.h;
  if (cells <= 900) return 40000;
  if (cells <= 2500) return 200000;
  return 60000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const G = { work: 0, budget: 750000 };
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved, work } = solvePuzzle(p, budgetFor(p), G);
  const rows = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  if (process.env.MAKEFUN_VERBOSE) console.error(id, solved ? 'solved' : 'UNSOLVED', 'work=' + work, 'gwork=' + G.work);
}
