// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Reads every puzzle.txt under $MAKEFUN_INPUT_DIR/<id>/ and writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt ('#' filled, '.' empty).
// All-or-nothing scoring per puzzle, so the goal is a complete valid grid
// for as many puzzles as possible within one deterministic work budget.
//
// Method (written from scratch in this session):
//   1. RRR relaxation (Douglas-Rachford): one consensus grid; each
//      round projects it onto the row constraints (min-cost placement
//      DP), reflects through that projection, projects the reflection
//      onto the column constraints, and moves the consensus by
//      beta*(colProj - rowProj). beta decays 0.3 -> 0.01 so the
//      iteration settles gently; the reflection is what escapes the
//      fixed points where plain averaged projections stall. This
//      settles most puzzles on its own.
//   2. Exact line solving: a forward/backward DP over each row/column
//      settles every cell that all consistent placements agree on.
//   3. Propagation to a fixed point over dirty rows/columns.
//   4. Depth-first search guided by the RRR consensus: when the
//      relaxation does not finish a puzzle, the search branches on
//      the cell the relaxation is most confident about (likely value
//      first) and can backtrack over any cell, so a wrong RRR guess
//      is corrected rather than fatal. Placement branching is used
//      only when no RRR consensus is available.
//   5. Deterministic work budgets only (counted line solves) and a
//      fixed RRR round count: no clock, no randomness, so two runs
//      on the same set produce identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// How many placements a branch line may have before we fall back to a
// single-cell branch.
const MAX_BRANCH_PLACEMENTS = 32;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

// ---------------------------------------------------------------------------
// Puzzle input / solution output
// ---------------------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Exact line solving
// ---------------------------------------------------------------------------

// Scratch buffers for one line solve, sized to the longest line. A solve
// never nests inside another solve on the same scratch: propagation calls
// it sequentially, and search trials copy the grid and solve on their own.
// The DP tables are reused across calls so the hot path allocates nothing.
class LineScratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  ways: Int32Array;
  fwdD: Float64Array;
  bwdD: Float64Array;
  fillDiff: Float64Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  line: Int8Array;
  out: Int8Array;
  projDp: Float64Array;
  projCh: Uint8Array;
  projPref: Float64Array;
  constructor(maxLen: number) {
    const cells = (maxLen + 1) * (maxLen + 2);
    this.fwd = new Uint8Array(cells);
    this.bwd = new Uint8Array(cells);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.ways = new Int32Array(cells);
    this.fwdD = new Float64Array(cells);
    this.bwdD = new Float64Array(cells);
    this.fillDiff = new Float64Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.line = new Int8Array(maxLen);
    this.out = new Int8Array(maxLen);
    this.projDp = new Float64Array(cells);
    this.projCh = new Uint8Array(cells);
    this.projPref = new Float64Array(maxLen + 1);
  }
}

// Solve one line exactly: `line` holds UNKNOWN/FILLED/EMPTY cells, `clue`
// the block lengths. Writes the forced cells into `out` (a cell forced
// filled in every placement, forced empty in every placement, else left
// UNKNOWN) and returns false when no placement fits the known cells.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: LineScratch): boolean {
  const L = line.length;
  const k = clue.length;
  // Prefix counts of EMPTY / FILLED for O(1) range queries (reused buffers).
  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  // Range tests are written out as prefix differences inline below (no
  // closures in the DP loops: a fresh closure per line solve costs more
  // than the DP itself at this size).

  // fwd[j * (L + 1) + i]: blocks 0..j-1 fit in [0, i). The tables are
  // reused across calls, so clear the rows this call will read (row
  // starts are read but never written by the loops below).
  const W1 = L + 1;
  const fwd = s.fwd;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && emptyBefore[i] - emptyBefore[st] === 0) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W1 + st - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * (L + 2) + i]: blocks j..k-1 fit in [i, L). Same clearing as fwd.
  const W2 = L + 2;
  const bwd = s.bwd;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  // A cell may be empty when some split puts it between blocks.
  s.canEmpty.fill(0);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        s.canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell may be filled when some block placement covers it.
  s.fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (emptyBefore[st + len] - emptyBefore[st] !== 0) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      s.fillMark[st]++;
      s.fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += s.fillMark[c];
    const f = run > 0;
    const e = s.canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count consistent placements of a line, saturating at `cap` (cap >= 2).
// Weighted placement counts for one line: fill[c] = total weight of
// placements (weight 1 each) that fill cell c, over all placements
// consistent with the current line. Returns the total placement count
// (0 means the line contradicts the grid). Doubles hold the counts:
// a 66-cell line has at most C(66,33) ~ 7e18 placements, and only the
// fill/total ratios are used, so double precision is plenty. Used only
// for branching guidance, never for deductions.
function lineMarginals(line: Int8Array, clue: number[], fill: Float64Array, s: LineScratch): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) {
    s.emptyBefore[i] = 0;
    s.filledBefore[i] = 0;
  }
  for (let i = 0; i < L; i++) {
    s.emptyBefore[i + 1] = s.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    s.filledBefore[i + 1] = s.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  // fwd[j * W1 + i]: number of ways to place blocks 0..j-1 in [0, i).
  // Recurrence mirrors solveLine exactly (boolean -> counting): either
  // cell i-1 is empty, or block j-1 ends at i (separator enforced, so
  // adjacent blocks never merge). A block may only cover non-EMPTY
  // cells; the separator cell before/after it must not be FILLED.
  const fwd = s.fwdD;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = s.filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[j * W1 + i - 1];
      const st = i - len;
      if (st >= 0 && s.emptyBefore[i] - s.emptyBefore[st] === 0) {
        if (j === 1) v += fwd[st];
        else if (st >= 1 && line[st - 1] !== FILLED) v += fwd[(j - 1) * W1 + st - 1];
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  // bwd[j * W2 + i]: number of ways to place blocks j..k-1 in [i, L).
  const bwd = s.bwdD;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = s.filledBefore[L] - s.filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[j * W2 + i + 1];
      const e = i + len;
      if (e <= L && s.emptyBefore[e] - s.emptyBefore[i] === 0) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * W2 + e + 1];
      }
      bwd[j * W2 + i] = v;
    }
  }
  // Weighted fill counts: for each block placement, weight = (ways to
  // place the earlier blocks before it) x (ways to place the later
  // blocks after it); a difference array spreads it over the block.
  for (let c = 0; c < L; c++) fill[c] = 0;
  for (let i = 0; i <= L; i++) s.fillDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (s.emptyBefore[st + len] - s.emptyBefore[st] !== 0) continue;
      const e = st + len;
      const left = j === 0 ? fwd[st] : st >= 1 && line[st - 1] !== FILLED ? fwd[j * W1 + st - 1] : 0;
      if (left === 0) continue;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right;
      s.fillDiff[st] += w;
      s.fillDiff[e] -= w;
    }
  }
  let acc = 0;
  for (let c = 0; c < L; c++) {
    acc += s.fillDiff[c];
    fill[c] = acc;
  }
  return total;
}

function countPlacements(line: Int8Array, clue: number[], cap: number, s: LineScratch): number {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  // ways[j * (L + 1) + i]: placements of blocks 0..j-1 inside [0, i), capped.
  const W1 = L + 1;
  const ways = s.ways;
  ways.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) ways[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (ways[j * W1 + i - 1] > 0 && line[i - 1] !== FILLED) n += ways[j * W1 + i - 1];
      const st = i - len;
      if (st >= 0 && emptyBefore[i] - emptyBefore[st] === 0) {
        let add = 0;
        if (j === 1) add = ways[st];
        else if (st >= 1 && line[st - 1] !== FILLED) add = ways[(j - 1) * W1 + st - 1];
        n += add;
      }
      ways[j * W1 + i] = n > cap ? cap : n;
    }
  }
  return ways[k * W1 + L];
}

// Enumerate every consistent placement of a line as a bitmask array of
// FILLED positions (only called when the count is small).
function enumPlacements(line: Int8Array, clue: number[], out: Int8Array[]): void {
  const L = line.length;
  const k = clue.length;
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j: number, pos: number): void => {
    if (j === k) {
      // Tail must hold no FILLED cell.
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    // Earliest start: after previous block + separator; latest start: room
    // for this block and the remaining ones.
    let minStart = pos;
    let maxStart = L - len;
    for (let t = j + 1; t < k; t++) maxStart -= clue[t] + 1;
    for (let st = minStart; st <= maxStart; st++) {
      let ok = true;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) ok = false;
      if (!ok) break; // a FILLED cell before the block can never be covered later
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) ok = false;
      if (!ok) continue;
      if (st > 0 && line[st - 1] === FILLED) continue;
      const e = st + len;
      if (j < k - 1 && e < L && line[e] === FILLED) continue;
      for (let i = st; i < e; i++) cur[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = st; i < e; i++) cur[i] = EMPTY;
    }
  };
  rec(0, 0);
}

// Minimum-cost placement of one line: returns the placement (as a
// FILLED/EMPTY array) that satisfies `clue` and minimises the sum of
// fillCost[c] over filled cells plus emptyCost[c] over empty cells.
// Used by the RRR relaxation: the cost is the squared distance to the
// current consensus, so the projection is the valid placement nearest
// to where the iteration thinks the line should be. Reuses the scratch
// DP tables so the hot RRR loop allocates nothing. dp[j][i] is the
// cheapest cost of the first j blocks inside the first i cells; a block
// ending at i starts at st = i - len, and for j > 1 the cell st-1 is
// the mandatory separator (charged as empty).
function projectLine(
  clue: number[],
  fillCost: Float64Array,
  emptyCost: Float64Array,
  L: number,
  s: LineScratch
): Int8Array {
  const k = clue.length;
  const W1 = L + 1;
  const dp = s.projDp;
  const ch = s.projCh;
  const pref = s.projPref;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + fillCost[i];
  dp.fill(0, 0, (k + 1) * W1);
  for (let j = 1; j <= k; j++) dp[j * W1 + 0] = Infinity;
  for (let i = 1; i <= L; i++) dp[i] = dp[i - 1] + emptyCost[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let best = dp[j * W1 + i - 1] + emptyCost[i - 1];
      let c = 0;
      const st = i - len;
      if (st >= 0 && (j === 1 || st >= 1)) {
        const before = j === 1 ? dp[st] : dp[(j - 1) * W1 + st - 1] + emptyCost[st - 1];
        const v = before + (pref[i] - pref[st]);
        if (v < best) {
          best = v;
          c = 1;
        }
      }
      dp[j * W1 + i] = best;
      ch[j * W1 + i] = c;
    }
  }
  const out = s.out.subarray(0, L);
  out.fill(EMPTY);
  let j = k;
  let i = L;
  while (j > 0) {
    if (ch[j * W1 + i] === 1) {
      const len = clue[j - 1];
      for (let cc = i - len; cc < i; cc++) out[cc] = FILLED;
      i -= len + 1;
      j--;
    } else {
      i--;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Propagation, probing, search
// ---------------------------------------------------------------------------

type Status = 'solved' | 'stuck' | 'contradiction';

class Solver {
  p: Puzzle;
  work = 0;
  nodes = 0;
  rootProbeWork = 0;
  budget: number;
  scratch: LineScratch;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  logit: Float64Array;
  margFill: Float64Array;
  rrrX: Float64Array | null = null;
  rrrXA: Uint8Array | null = null;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    const m = Math.max(p.width, p.height);
    this.scratch = new LineScratch(m);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.logit = new Float64Array(p.width * p.height);
    this.margFill = new Float64Array(m);
  }

  // Line solving to a fixed point on `grid` (changed in place). Only the
  // dirty rows/cols are re-solved; all dirty by default.
  propagate(grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'stuck';
        if (!solveLine(this.rowBuf, rows[y], this.rowOut, this.scratch)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'stuck';
        if (!solveLine(this.colBuf, cols[x], this.colOut, this.scratch)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: Int8Array): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(clueOf(col), cols[x])) return false;
    }
    return true;
  }

  // One trial: set `cell` to `value` on a copy, propagate from its row/col.
  private trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const { width: W, height: H } = this.p;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[Math.floor(cell / W)] = 1;
    dc[cell % W] = 1;
    return { grid: g, status: this.propagate(g, dr, dc) };
  }

  // Probing on `grid` (changed in place): every unknown cell tried filled
  // and empty; a contradicting value is ruled out, cells both trials agree
  // on are kept. Stops when a pass moves nothing or the work budget runs out.
  probe(grid: Int8Array): Status {
    let status = this.propagate(grid);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= this.budget) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.work >= this.budget) return 'stuck';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const r = this.propagate(grid);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // The narrowest line (fewest consistent placements, at least 2) to branch
  // on: {isRow, index, placements}. Null when no line is narrow enough.
  // Only candidate lines get their placements counted: tight ones (little
  // slack, so few placements) and the ones with the fewest unknown cells.
  // Counting every line at every node costs ~90% of the work budget, and
  // the narrowest line is almost always among these candidates.
  private narrowLine(grid: Int8Array): { isRow: boolean; index: number; placements: Int8Array[] } | null {
    const { width: W, height: H, rows, cols } = this.p;
    type Cand = { isRow: boolean; index: number; clue: number[]; len: number; unknown: number; slack: number };
    const cands: Cand[] = [];
    const scan = (isRow: boolean, index: number, clue: number[], len: number): void => {
      let unknown = 0;
      for (let i = 0; i < len; i++) {
        const c = isRow ? grid[index * W + i] : grid[i * W + index];
        if (c === UNKNOWN) unknown++;
      }
      if (unknown === 0) return;
      let sum = 0;
      for (const b of clue) sum += b;
      const slack = clue.length === 0 ? len : len - (sum + clue.length - 1);
      cands.push({ isRow, index, clue, len, unknown, slack });
    };
    for (let y = 0; y < H; y++) scan(true, y, rows[y], W);
    for (let x = 0; x < W; x++) scan(false, x, cols[x], H);
    if (cands.length === 0) return null;
    const byUnknown = cands.slice().sort((a, b) => a.unknown - b.unknown);
    const picked = new Set<string>();
    const take: Cand[] = [];
    const add = (c: Cand): void => {
      const key = (c.isRow ? 'r' : 'c') + c.index;
      if (!picked.has(key)) {
        picked.add(key);
        take.push(c);
      }
    };
    for (let i = 0; i < Math.min(8, byUnknown.length); i++) add(byUnknown[i]);
    for (const c of cands) if (c.slack <= 8) add(c);
    let best: { isRow: boolean; index: number; count: number } | null = null;
    const line = this.scratch.line;
    for (const c of take) {
      for (let i = 0; i < c.len; i++) line[i] = c.isRow ? grid[c.index * W + i] : grid[i * W + c.index];
      const n = countPlacements(line.subarray(0, c.len), c.clue, MAX_BRANCH_PLACEMENTS + 1, this.scratch);
      this.work += 1;
      if (n >= 2 && n <= MAX_BRANCH_PLACEMENTS && (best === null || n < best.count)) {
        best = { isRow: c.isRow, index: c.index, count: n };
      }
    }
    if (best === null) return null;
    const placements: Int8Array[] = [];
    const len = best.isRow ? W : H;
    const clue = best.isRow ? rows[best.index] : cols[best.index];
    for (let i = 0; i < len; i++) line[i] = best.isRow ? grid[best.index * W + i] : grid[i * W + best.index];
    enumPlacements(line.subarray(0, len), clue, placements);
    return { isRow: best.isRow, index: best.index, placements };
  }

  // First unknown cell of the line (row or column) with the fewest unknown
  // cells: the single-cell fallback branch.
  private fallbackCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // The unknown cell with the strongest placement-marginal signal: for
  // every line, count (with weights) how many consistent placements fill
  // each cell; the row and column log-odds add (naive Bayes) into one
  // score per cell. The most extreme cell is the one the constraints
  // agree on most, so branching on it first — and trying its likely
  // value first — is decimation with backtracking. Returns null when
  // the signal is flat (near a coin flip), in which case placement
  // branching is the better move. Costs one work unit per line.
  private marginalCell(grid: Int8Array): { cell: number; value: number } | null {
    const { width: W, height: H, rows, cols } = this.p;
    const logit = this.logit;
    for (let i = 0; i < logit.length; i++) logit[i] = 0;
    const s = this.scratch;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) s.line[x] = grid[y * W + x];
      const total = lineMarginals(s.line.subarray(0, W), rows[y], this.margFill, s);
      this.work += 1;
      if (total <= 0) return null;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const p = this.margFill[x] / total;
        const q = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
        logit[y * W + x] += Math.log(q / (1 - q));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) s.line[y] = grid[y * W + x];
      const total = lineMarginals(s.line.subarray(0, H), cols[x], this.margFill, s);
      this.work += 1;
      if (total <= 0) return null;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const p = this.margFill[y] / total;
        const q = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
        logit[y * W + x] += Math.log(q / (1 - q));
      }
    }
    let best = -1;
    let bestAbs = 0;
    for (let i = 0; i < logit.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const a = Math.abs(logit[i]);
      if (a > bestAbs) {
        bestAbs = a;
        best = i;
      }
    }
    if (best < 0 || bestAbs < 0.05) return null;
    return { cell: best, value: logit[best] > 0 ? FILLED : EMPTY };
  }

  // Depth-first search for one solution. Returns the solved grid or null.
  // Nodes settle by propagation only, except shallow nodes (depth 1..probeDepth)
  // which also probe; the root was already probed by solve(), so depth 0
  // never probes twice. Probing inside the search is the main cost, so
  // large puzzles search on propagation + placement branching alone.
  private dfs(grid: Int8Array, depth: number, probeDepth: number): Int8Array | null {
    if (this.work >= this.budget) return null;
    this.nodes += 1;
    const status = depth > 0 && depth <= probeDepth ? this.probe(grid) : this.propagate(grid);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || this.work >= this.budget) return null;
    // Placement branching is powerful but expensive (it enumerates
    // placements for the narrowest line). When RRR guidance is
    // available, single-cell branching on the relaxation's most
    // confident cell is far cheaper per node and the guidance is
    // accurate enough that the extra nodes are worth it; skip the
    // placement branch entirely in that case.
    const rx0 = this.rrrX;
    const narrow = rx0 === null ? this.narrowLine(grid) : null;
    if (narrow !== null) {
      const { width: W } = this.p;
      const rx = this.rrrX;
      if (rx === null) this.marginalCell(grid);
      const scored = narrow.placements.map((pl) => {
        let score = 0;
        if (narrow.isRow) {
          for (let i = 0; i < pl.length; i++) {
            const cell = narrow.index * W + i;
            score += pl[i] === FILLED ? (rx !== null ? rx[cell] : this.logit[cell]) : rx !== null ? 1 - rx[cell] : -this.logit[cell];
          }
        } else {
          for (let i = 0; i < pl.length; i++) {
            const cell = i * W + narrow.index;
            score += pl[i] === FILLED ? (rx !== null ? rx[cell] : this.logit[cell]) : rx !== null ? 1 - rx[cell] : -this.logit[cell];
          }
        }
        return { pl, score };
      });
      scored.sort((a, b) => b.score - a.score);
      for (const { pl: placement } of scored) {
        const g = grid.slice();
        if (narrow.isRow) {
          for (let i = 0; i < placement.length; i++) g[narrow.index * W + i] = placement[i];
        } else {
          for (let i = 0; i < placement.length; i++) g[i * W + narrow.index] = placement[i];
        }
        const found = this.dfs(g, depth + 1, probeDepth);
        if (found !== null) return found;
        if (this.work >= this.budget) return null;
      }
      return null;
    }
    // No narrow line: fall back to the RRR-guided single cell (the free
    // cell the relaxation is most confident about), else the marginals.
    const rx = this.rrrX;
    if (rx !== null) {
      let best = -1;
      let bestAbs = -1;
      let bestVal = FILLED;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const a = Math.abs(rx[i] - 0.5);
        if (a > bestAbs) {
          bestAbs = a;
          best = i;
          bestVal = rx[i] >= 0.5 ? FILLED : EMPTY;
        }
      }
      if (best >= 0) {
        const order = bestVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
        for (const v of order) {
          const g = grid.slice();
          g[best] = v;
          const found = this.dfs(g, depth + 1, probeDepth);
          if (found !== null) return found;
          if (this.work >= this.budget) return null;
        }
        return null;
      }
    }
    const marg = this.marginalCell(grid);
    if (marg !== null) {
      const order = marg.value === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of order) {
        const g = grid.slice();
        g[marg.cell] = v;
        const found = this.dfs(g, depth + 1, probeDepth);
        if (found !== null) return found;
        if (this.work >= this.budget) return null;
      }
      return null;
    }
    const cell = this.fallbackCell(grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const found = this.dfs(g, depth + 1, probeDepth);
      if (found !== null) return found;
      if (this.work >= this.budget) return null;
    }
    return null;
  }

  // Douglas-Rachford / relaxed-reflect-reflect relaxation.
  // One consensus grid x. Each round: project x onto the row constraints
  // (xA, every row a valid placement), reflect through it, project the
  // reflection onto the column constraints (xB), and move x by
  // beta*(xB - xA). The reflection is what lets the iteration escape
  // the fixed points where plain averaged projections stall. beta starts
  // at 0.3 and decays to 0.01 so the iteration settles gently; a slow
  // decay is what makes the large puzzles converge at all. Returns the
  // row projection xA as a FILLED/EMPTY grid plus the column projection
  // xB, so the caller can see which cells the two sides agree on.
  rrr(maxRounds: number): { solved: boolean; grid: Int8Array; xB: Uint8Array; rounds: number; disagree: number } {
    const { width: W, height: H, rows, cols } = this.p;
    const N = W * H;
    const x = new Float64Array(N);
    const xA = new Uint8Array(N);
    const xB = new Uint8Array(N);
    for (let y = 0; y < H; y++) {
      const rd = rows[y].reduce((a, b) => a + b, 0) / W;
      for (let xx = 0; xx < W; xx++) {
        const cd = cols[xx].reduce((a, b) => a + b, 0) / H;
        x[y * W + xx] = (rd + cd) / 2;
      }
    }
    const m = Math.max(W, H);
    const fillCost = new Float64Array(m);
    const emptyCost = new Float64Array(m);
    const toGrid = (u: Uint8Array): Int8Array => {
      const g = new Int8Array(N);
      for (let i = 0; i < N; i++) g[i] = u[i] === 1 ? FILLED : EMPTY;
      return g;
    };
    for (let r = 0; r < maxRounds; r++) {
      for (let y = 0; y < H; y++) {
        for (let xx = 0; xx < W; xx++) {
          const v = x[y * W + xx];
          fillCost[xx] = (1 - v) * (1 - v);
          emptyCost[xx] = v * v;
        }
        const out = projectLine(rows[y], fillCost, emptyCost, W, this.scratch);
        for (let xx = 0; xx < W; xx++) xA[y * W + xx] = out[xx] === FILLED ? 1 : 0;
      }
      for (let xx = 0; xx < W; xx++) {
        for (let y = 0; y < H; y++) {
          const v = 2 * xA[y * W + xx] - x[y * W + xx];
          fillCost[y] = (1 - v) * (1 - v);
          emptyCost[y] = v * v;
        }
        const out = projectLine(cols[xx], fillCost, emptyCost, H, this.scratch);
        for (let y = 0; y < H; y++) xB[y * W + xx] = out[y] === FILLED ? 1 : 0;
      }
      let agree = true;
      for (let i = 0; i < N; i++) if (xA[i] !== xB[i]) { agree = false; break; }
      this.rrrX = x;
      this.rrrXA = xA;
      if (agree) return { solved: true, grid: toGrid(xA), xB, rounds: r + 1, disagree: 0 };
      if (this.verify(toGrid(xA))) return { solved: true, grid: toGrid(xA), xB, rounds: r + 1, disagree: 0 };
      if (this.verify(toGrid(xB))) return { solved: true, grid: toGrid(xB), xB, rounds: r + 1, disagree: 0 };
      const beta = 0.3 + (0.01 - 0.3) * (r / maxRounds);
      for (let i = 0; i < N; i++) x[i] += beta * (xB[i] - xA[i]);
    }
    let disagree = 0;
    for (let i = 0; i < N; i++) if (xA[i] !== xB[i]) disagree++;
    this.rrrX = x;
    this.rrrXA = xA;
    return { solved: false, grid: toGrid(xA), xB, rounds: maxRounds, disagree };
  }

  // Solve one puzzle: RRR relaxation first (it settles most puzzles on
  // its own). When it does not, the search runs from scratch but guided
  // by the RRR consensus: the relaxation's per-cell values steer every
  // branch (most confident cell first, likely value first), and the
  // search can backtrack over any cell, so a wrong RRR guess is
  // corrected rather than fatal. The root probe is skipped when RRR
  // guidance is available (the relaxation already did that work).
  // A null answer means the budget ran out; the caller writes the best
  // grid it has (partial).
  solve(): { grid: Int8Array; solved: boolean } {
    const { width: W, height: H } = this.p;
    const N = W * H;
    const area = N;
    const rrrRounds = area <= 900 ? 1000 : area <= 2600 ? 3000 : 2500;
    const rr = this.rrr(rrrRounds);
    if (rr.solved) return { grid: rr.grid, solved: true };
    const probeDepth = area >= 3600 ? 0 : 1;
    const grid = new Int8Array(N);
    const found = this.dfs(grid, 0, probeDepth);
    if (found !== null) return { grid: found, solved: true };
    return { grid, solved: false };
  }
}

// Work budget per puzzle by size (deterministic: a function of the puzzle
// alone, never of the clock). The large puzzles cannot be finished by
// this DFS at any affordable budget (1.6M work still fails), so their
// budget is deliberately small: they fail fast instead of burning the
// 60 s wall. Measured ~30k work/s here, so the whole set stays near
// ~20 s locally with a wide margin under the 60 s wall.
function budgetFor(p: Puzzle): number {
  const area = p.width * p.height;
  if (area <= 900) return 120_000;
  if (area <= 2600) return 150_000;
  return 100_000;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, budgetFor(puzzle));
  const { grid, solved } = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
