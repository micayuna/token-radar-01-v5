// Token Radar v5 — the model.
//
// Every number in the board is computed from the sealed snapshot itself.
// No protocol name is ever special-cased: the same functions score all 758
// protocols, and the board is whatever those functions rank highest.
//
// Pipeline (all deterministic; one seeded RNG, seed 20261209):
//   1. Size curve: Huber log-log fit of ln(mcap) on ln(TVL) over the comps
//      (protocols that record a token, pass the visible-legs rule, are not
//      CDP, and have a market-cap/TVL ratio in [0.005, 50] — ratios outside
//      that band are stablecoin/outlier artefacts, not a fittable size
//      relation — fitted on the raw log market cap, no winsorisation). An
//      augmented curve (age, positive growth, chain count) is kept only
//      when repeated 2-fold x5 cross-validation says it wins.
//   2. Value ladder: launch value is DEFINED as curve x category multiple
//      (the category factor is a structural prior with coefficient 1.0, not
//      a fitted term). The ladder then tests DEVIATIONS from that prior:
//      a fitted scaling of log(catFactor) — contribution (coef-1.0) x
//      log(catFactor), tested with the factor computed TRAIN-ONLY so the
//      fitted scaling cannot leak a protocol's own ratio — plus add-on
//      terms (growth, age, chain count, ...), each tested by the mean+t
//      rule below. A slug-length placebo is run as a negative control and
//      is never a candidate for keeping.
//      Category factor, per category (full comps for the final model):
//      peerMultiple = exp(median log(mcap/TVL) shrunk toward the global
//      median log(mcap/TVL) with pseudo-count +5); catFactor =
//      clamp(peerMultiple/globalMultiple, 0.2, 5); the ladder feature is
//      log(max(0.05, catFactor)). Why a prior, not a fitted term: the
//      fitted category effect does NOT generalise held-out — train-only
//      delta -0.153 to -0.212, leave-one-out delta -0.012 (neutral), while
//      the full-data figure (+0.243) is leakage, because 10 of 25 comp
//      categories are singletons so a full-data factor contains the
//      protocol's own ratio. The prior is neutral held-out, so it is kept
//      as the definition of launch value; a fitted scaling is kept only
//      if the mean+t test validates it, otherwise the 1.0 prior stands.
//   3. Token odds: logistic P(records a token). Selection is repeated
//      2-fold x5 on Brier, with a direction gate on every growth term.
//      CONDITIONING FIX (the v4 flaw): the cross-section says old protocols
//      are more likely to ALREADY record a token, but a protocol that has
//      run for years and still records no token is evidence it may NEVER
//      launch — the two probabilities point opposite ways. So age (ageLog)
//      and missing-age (missAge) are NOT candidates for the odds model at
//      all: no blind bonus for a missing listed_at, and no reward for being
//      old-and-still-tokenless. Age still shapes launch value through the
//      curve/ladder, where its sign is validated held-out. Odds are Platt
//      calibrated out-of-fold, and a peer-rate blend is tried and kept only
//      when it improves Brier on both halves of a nested split. The
//      dashboard reports AUC/Brier for the odds the board ACTUALLY uses
//      (blend if kept, otherwise the Platt-calibrated logistic), full-fit
//      and held-out — never the empty-logistic metrics.
//   4. Rank ranges + value bands: 200 bootstrap resamples of the comps,
//      refitting curve + kept ladder terms. The P25-P75 band's half-width
//      is z times the row's spread, where the spread combines the bootstrap
//      fit spread and the curve's residual sigma IN QUADRATURE
//      (sqrt(a^2 + b^2)) — not stacked multiplicatively — and z is
//      calibrated so held-out comps land inside the band about 50% of the
//      time, because P25-P75 IS a 50% interval by definition.
//
// Selection rule (odds AND ladder, uniform) — mean+t, NOT both-folds:
//   a term is kept only when (i) its mean delta over the 10 folds beats
//   the materiality threshold (Brier > 0.002, RMSE > 0.02), AND (ii)
//   t = mean / (sd / sqrt(10)) > 1.5 over the 10 folds, AND (iii) the
//   direction gate passes (a growth term only with a non-negative
//   coefficient). Why: per-fold Brier noise is ~0.011, larger than the
//   typical real delta (0.003-0.009), so counting "won both folds in how
//   many of 5 repeats" has no power — a real +0.0087 improvement (the
//   category peer rate) won both folds in only 2 of 5 repeats. The mean
//   over 10 folds is the informative statistic. Every trial row records
//   mean delta, sd of the delta, t, fold wins (of 10), coefficient and
//   reason.
//   5. Farm economics: bridge $3 + 0.3% swap on the capital + gas at the
//      mid-point of the protocol's cheapest chain; claim is pro-rata,
//      implied x 7.5e-7. Worth / Marginal / Skip follow from net dollars
//      and dollars per hour, never from a tuned threshold.
//
// Board shape: 40 watchlist + 138 below-floor + 20 off-list = 198 rows.
// Ledger: 758 = 198 ranked + 416 live-token + 144 set-aside, all counted
// from the snapshot at run time.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export const MODEL_VERSION = 'radar-5';
const SEED = 20261209;
const DAY_MS = 86_400_000;
const CLAIM_RATE = 7.5e-7;
const BRIDGE_USD = 3;
const SWAP_RATE = 0.003;

// ---------------------------------------------------------------- utilities

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
export const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
export const round2 = (n: number): number => Math.round(n * 100) / 100;

export function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

export function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

export function sd(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) * (b - m), 0) / (xs.length - 1));
}

/**
 * Mean+t summary of a trial's per-fold deltas (current minus trial, so a
 * positive delta is an improvement). t = mean / (sd / sqrt(n)); with sd 0
 * a positive mean is decisive (t = 999) and a non-positive mean is not
 * (t = 0). foldWins counts the folds where the trial beats the current
 * model — descriptive only, never the kept rule.
 */
export function deltaStats(currentPerFold: number[], trialPerFold: number[]): { meanDelta: number; sdDelta: number; tStat: number; foldWins: number } {
  const deltas = currentPerFold.map((v, i) => v - trialPerFold[i]!);
  const meanDelta = mean(deltas);
  const sdDelta = sd(deltas);
  const tStat = sdDelta < 1e-12 ? (meanDelta > 0 ? 999 : 0) : meanDelta / (sdDelta / Math.sqrt(deltas.length));
  return { meanDelta, sdDelta, tStat, foldWins: deltas.filter((d) => d > 0).length };
}

export function shuffled<T>(xs: T[], rng: () => number): T[] {
  const a = [...xs];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = a[i]!; a[i] = a[j]!; a[j] = t;
  }
  return a;
}

export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export function fnv1a(text: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

/** Solve A x = b by Gaussian elimination with partial pivoting; ridge guards singularity. */
export function solveLinear(aIn: number[][], bIn: number[]): number[] {
  const n = bIn.length;
  const a = aIn.map((row) => [...row]);
  const b = [...bIn];
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r]![col]!) > Math.abs(a[piv]![col]!)) piv = r;
    if (Math.abs(a[piv]![col]!) < 1e-12) { a[piv]![col] = 1e-12; }
    if (piv !== col) { const t = a[col]!; a[col] = a[piv]!; a[piv] = t; const tb = b[col]!; b[col] = b[piv]!; b[piv] = tb; }
    for (let r = col + 1; r < n; r++) {
      const f = a[r]![col]! / a[col]![col]!;
      for (let c = col; c < n; c++) a[r]![c]! -= f * a[col]![c]!;
      b[r]! -= f * b[col]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r]!;
    for (let c = r + 1; c < n; c++) s -= a[r]![c]! * x[c]!;
    x[r] = s / a[r]![r]!;
  }
  return x;
}

/** Ridge OLS: X rows, y values, returns coefficients (first is the intercept). */
export function ols(xRows: number[][], y: number[], ridge = 1e-6): number[] {
  const k = xRows[0]!.length + 1;
  const a: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const b = new Array<number>(k).fill(0);
  for (let i = 0; i < xRows.length; i++) {
    const row = [1, ...xRows[i]!];
    for (let r = 0; r < k; r++) {
      b[r]! += row[r]! * y[i]!;
      for (let c = 0; c < k; c++) a[r]![c]! += row[r]! * row[c]!;
    }
  }
  for (let r = 1; r < k; r++) a[r]![r]! += ridge;
  return solveLinear(a, b);
}

export function olsPredict(beta: number[], feats: number[]): number {
  let s = beta[0]!;
  for (let i = 0; i < feats.length; i++) s += beta[i + 1]! * feats[i]!;
  return s;
}

/** Huber IRLS fit of y on features (rows without intercept); returns beta with intercept first. */
export function huberFit(xRows: number[][], y: number[], iters = 15): number[] {
  let beta = ols(xRows, y);
  const delta = 1.345;
  for (let it = 0; it < iters; it++) {
    const res = xRows.map((row, i) => y[i]! - olsPredict(beta, row));
    const mad = median(res.map((r) => Math.abs(r - median(res))));
    const sigma = Math.max(1e-6, 1.4826 * mad);
    const w = res.map((r) => {
      const u = Math.abs(r) / (delta * sigma);
      return u <= 1 ? 1 : 1 / u;
    });
    const k = xRows[0]!.length + 1;
    const a: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
    const b = new Array<number>(k).fill(0);
    for (let i = 0; i < xRows.length; i++) {
      const row = [1, ...xRows[i]!];
      for (let r = 0; r < k; r++) {
        b[r]! += w[i]! * row[r]! * y[i]!;
        for (let c = 0; c < k; c++) a[r]![c]! += w[i]! * row[r]! * row[c]!;
      }
    }
    for (let r = 1; r < k; r++) a[r]![r]! += 1e-6;
    const next = solveLinear(a, b);
    const shift = Math.max(...next.map((v, i) => Math.abs(v - beta[i]!)));
    beta = next;
    if (shift < 1e-9) break;
  }
  return beta;
}

/** Logistic IRLS with a small ridge; returns beta with intercept first. */
export function logisticFit(xRows: number[][], y: number[], iters = 30): number[] {
  const k = xRows[0]!.length + 1;
  let beta = new Array<number>(k).fill(0);
  beta[0] = Math.log((mean(y) + 1e-6) / (1 - mean(y) + 1e-6));
  for (let it = 0; it < iters; it++) {
    const a: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
    const b = new Array<number>(k).fill(0);
    for (let i = 0; i < xRows.length; i++) {
      const row = [1, ...xRows[i]!];
      const p = clamp(sigmoid(olsPredict(beta, xRows[i]!)), 1e-6, 1 - 1e-6);
      const w = p * (1 - p);
      const z = olsPredict(beta, xRows[i]!) + (y[i]! - p) / w;
      for (let r = 0; r < k; r++) {
        b[r]! += w * row[r]! * z;
        for (let c = 0; c < k; c++) a[r]![c]! += w * row[r]! * row[c]!;
      }
    }
    for (let r = 1; r < k; r++) a[r]![r]! += 1e-4;
    const next = solveLinear(a, b);
    const shift = Math.max(...next.map((v, i) => Math.abs(v - beta[i]!)));
    beta = next;
    if (shift < 1e-8) break;
  }
  return beta;
}

export function auc(scores: number[], y: number[]): number {
  const pos = y.filter((v) => v === 1).length;
  const neg = y.length - pos;
  if (pos === 0 || neg === 0) return 0.5;
  const order = scores.map((s, i) => [s, y[i]!] as const).sort((a, b) => a[0] - b[0]);
  let rankSum = 0;
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1]![0] === order[i]![0]) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let t = i; t <= j; t++) if (order[t]![1] === 1) rankSum += avgRank;
    i = j + 1;
  }
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

export function brier(preds: number[], y: number[]): number {
  return mean(preds.map((p, i) => (p - y[i]!) * (p - y[i]!)));
}

export function rmse(preds: number[], y: number[]): number {
  return Math.sqrt(mean(preds.map((p, i) => (p - y[i]!) * (p - y[i]!))));
}

/** Standardiser fitted on train rows: returns {means, sds, apply}. */
export function standardiser(rows: number[][]): { apply: (row: number[]) => number[]; means: number[]; sds: number[] } {
  const d = rows[0]!.length;
  const means: number[] = [];
  const sds: number[] = [];
  for (let j = 0; j < d; j++) {
    const col = rows.map((r) => r[j]!);
    means.push(mean(col));
    sds.push(Math.max(1e-9, sd(col)));
  }
  return { means, sds, apply: (row) => row.map((v, j) => (v - means[j]!) / sds[j]!) };
}

// ---------------------------------------------------------------- snapshot shape

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try { raw = JSON.parse(text); } catch { throw new SnapshotError('snapshot.json is not JSON'); }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

// ---------------------------------------------------------------- visible legs

const EXCLUDED_CATEGORIES = new Set(['CEX', 'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);
const EXCHANGE_PREFIXES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

/** The watchlist rule's visible legs, from the snapshot's own fields only. */
export function passesVisibleLegs(p: SnapshotProtocol): boolean {
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) return false;
  if (VERSIONED.test(p.name)) return false;
  if (WRAPPED_WORD.test(p.name)) return false;
  if (EXCHANGE_PREFIXES.some((x) => p.name.startsWith(x))) return false;
  return true;
}

/** A protocol records a token when any of the three token fields is set. */
export function recordsToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null || p.gecko_id !== null || p.symbol !== null;
}

export function isPreToken(p: SnapshotProtocol): boolean {
  return !recordsToken(p);
}

/** Board-rankable: pre-token and passes every visible leg. CDP is rankable here (it is only barred from the curve comps). */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && passesVisibleLegs(p);
}

export const clipGrowth = (g: number | null): number => clamp(g ?? 0, -60, 120);
export const growthPos = (g: number | null): number => Math.max(0, clipGrowth(g)) / 100;
export const ageLog = (age: number | null): number => Math.log1p(age ?? 0);

// ---------------------------------------------------------------- size curve

export interface CurveFit {
  spec: 'base' | 'augmented';
  beta: number[];
  intercept: number;
  slopeLogTvl: number;
  r2: number;
  rmseLn: number;
  sigma: number;
  n: number;
  winsorLo: number;
  winsorHi: number;
  logTvlMean: number;
  augmentedKept: boolean;
  augmentedMeanRmse: number;
  baseMeanRmse: number;
  augmentedWins: number;
}

export interface CompRow {
  p: SnapshotProtocol;
  age: number | null;
  logTvl: number;
  logMcap: number;
  logMcapWin: number;
}

/** Curve features: [ln(TVL)] for base, + [ageLog, growthPos, ln(chains)] for augmented. */
export function curveFeatures(c: CompRow, augmented: boolean): number[] {
  const base = [c.logTvl];
  if (!augmented) return base;
  return [...base, ageLog(c.age), growthPos(c.p.change_7d), Math.log(Math.max(1, c.p.chains.length))];
}

export function fitCurve(comps: CompRow[], augmented: boolean): { beta: number[]; preds: number[]; r2: number; rmseLn: number; sigma: number } {
  const y = comps.map((c) => c.logMcapWin);
  const x = comps.map((c) => curveFeatures(c, augmented));
  const beta = huberFit(x, y);
  const preds = x.map((row) => olsPredict(beta, row));
  const res = y.map((v, i) => v - preds[i]!);
  const ym = mean(y);
  const ssTot = y.reduce((a, v) => a + (v - ym) * (v - ym), 0);
  const ssRes = res.reduce((a, v) => a + v * v, 0);
  return { beta, preds, r2: ssTot === 0 ? 0 : 1 - ssRes / ssTot, rmseLn: Math.sqrt(ssRes / Math.max(1, y.length)), sigma: sd(res) };
}

/** Repeated 2-fold x5 CV RMSE of the curve spec on the comps (folds by seeded shuffle). */
export function curveCvRmse(comps: CompRow[], augmented: boolean): { meanRmse: number; foldWins: number; perFold: number[] } {
  const perFold: number[] = [];
  let wins = 0;
  for (let rep = 0; rep < 5; rep++) {
    const order = shuffled(comps, mulberry32(SEED + 100 + rep));
    const half = Math.floor(order.length / 2);
    const folds: [CompRow[], CompRow[]][] = [[order.slice(0, half), order.slice(half)], [order.slice(half), order.slice(0, half)]];
    for (const [train, test] of folds) {
      const beta = huberFit(train.map((c) => curveFeatures(c, augmented)), train.map((c) => c.logMcapWin));
      const preds = test.map((c) => olsPredict(beta, curveFeatures(c, augmented)));
      perFold.push(rmse(preds, test.map((c) => c.logMcapWin)));
    }
  }
  return { meanRmse: mean(perFold), foldWins: wins, perFold };
}

export function buildComps(snapshot: Snapshot): CompRow[] {
  // Ratio guard — a data-quality screen for fitting (the v4 rule, dropped
  // in the first v5 run): a market-cap/TVL ratio outside [0.005, 50] is
  // not a size relation that can be fitted. In this snapshot the excluded
  // comps sit at 0.0006-0.0029 or at 400.2 — a near-zero market cap against
  // a large TVL, or a stablecoin-scale market cap against a tiny TVL.
  // Without the guard those outliers drag the fit to R² 0.111 / RMSE 1.94
  // (n=89); with it the fit is R² 0.213 / RMSE 1.70 (n=85).
  // No winsorisation: the 1-99% winsorisation of log mcap in the first v5
  // run shrank the total variance instead of removing the outliers, so
  // logMcapWin now carries the raw log market cap. The field keeps its
  // name so the fit and scoring code below is untouched.
  return snapshot.protocols
    .filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && passesVisibleLegs(p) && p.category !== 'CDP'
      && p.mcap_usd / p.tvl_usd >= 0.005 && p.mcap_usd / p.tvl_usd <= 50)
    .map((p) => ({ p, age: ageDays(snapshot.as_of, p.listed_at), logTvl: Math.log(p.tvl_usd), logMcap: Math.log(p.mcap_usd!), logMcapWin: Math.log(p.mcap_usd!) }))
    .sort((a, b) => (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
}

export function fitSizeCurve(comps: CompRow[]): CurveFit {
  const baseCv = curveCvRmse(comps, false);
  const augCv = curveCvRmse(comps, true);
  // Augmented wins a fold when its RMSE beats base on that same fold.
  let augWins = 0;
  for (let i = 0; i < baseCv.perFold.length; i++) if (augCv.perFold[i]! < baseCv.perFold[i]!) augWins++;
  // Kept rule for the augmented curve only (the ladder and odds use the
  // mean+t rule instead): lower mean RMSE and wins at least 6 of the 10
  // folds (both folds in >=3 of 5 repeats is implied by >=6 wins with
  // both-fold wins counted per repeat below).
  let bothFoldWins = 0;
  for (let rep = 0; rep < 5; rep++) {
    const a0 = augCv.perFold[rep * 2]! < baseCv.perFold[rep * 2]!;
    const a1 = augCv.perFold[rep * 2 + 1]! < baseCv.perFold[rep * 2 + 1]!;
    if (a0 && a1) bothFoldWins++;
  }
  const augmentedKept = augCv.meanRmse < baseCv.meanRmse && bothFoldWins >= 3;
  const spec = augmentedKept ? 'augmented' : 'base';
  const fit = fitCurve(comps, augmentedKept);
  const ys = comps.map((c) => c.logMcapWin).sort((a, b) => a - b);
  return {
    spec,
    beta: fit.beta,
    intercept: fit.beta[0]!,
    slopeLogTvl: fit.beta[1]!,
    r2: fit.r2,
    rmseLn: fit.rmseLn,
    sigma: fit.sigma,
    n: comps.length,
    // No winsorisation any more (see buildComps): these now report the
    // observed range of log mcap over the comps, kept only so the CurveFit
    // shape is unchanged.
    winsorLo: ys[0]!,
    winsorHi: ys[ys.length - 1]!,
    logTvlMean: mean(comps.map((c) => c.logTvl)),
    augmentedKept,
    augmentedMeanRmse: augCv.meanRmse,
    baseMeanRmse: baseCv.meanRmse,
    augmentedWins: augWins,
  };
}

/** Walk-forward, v4 definition: DATED comps only, ordered by listed_at;
 *  the EARLIER half trains, the LATER half tests (50/50). Undated comps
 *  are excluded — they cannot be ordered in time, and including them
 *  (sorted last, 62/38) gave a 2.09 that is not comparable with v4's 1.659. */
export function walkForward(comps: CompRow[], curve: CurveFit): { rmse: number; flatRmse: number; nTest: number; nTrain: number } {
  const dated = comps
    .filter((c) => c.p.listed_at !== null)
    .sort((a, b) => {
      const da = a.p.listed_at!;
      const db = b.p.listed_at!;
      return da < db ? -1 : da > db ? 1 : a.p.slug < b.p.slug ? -1 : 1;
    });
  const nTrain = Math.floor(dated.length / 2);
  const train = dated.slice(0, nTrain);
  const test = dated.slice(nTrain);
  const beta = huberFit(train.map((c) => curveFeatures(c, curve.spec === 'augmented')), train.map((c) => c.logMcapWin));
  const preds = test.map((c) => olsPredict(beta, curveFeatures(c, curve.spec === 'augmented')));
  const flat = mean(train.map((c) => c.logMcapWin));
  return { rmse: rmse(preds, test.map((c) => c.logMcapWin)), flatRmse: rmse(test.map(() => flat), test.map((c) => c.logMcapWin)), nTest: test.length, nTrain };
}

export function curvePredict(curve: CurveFit, p: SnapshotProtocol, asOf: string): number {
  const c: CompRow = {
    p,
    age: ageDays(asOf, p.listed_at),
    logTvl: Math.log(Math.max(1, p.tvl_usd)),
    logMcap: 0,
    logMcapWin: 0,
  };
  return olsPredict(curve.beta, curveFeatures(c, curve.spec === 'augmented'));
}

// ---------------------------------------------------------------- value ladder

export interface LadderTerm {
  name: string;
  /** For catMultLog: the TOTAL fitted category coefficient (prior 1.0 +
   *  fitted deviation); its launch contribution is (coef - 1.0) x
   *  log(catFactor). For add-on terms: the existing std*sd figure. */
  coef: number;
  stdCoef: number;
  meanRmseDelta: number;
  bothFoldWins: number;
  sdRmseDelta: number;
  tStat: number;
  foldWins: number;
}

export interface LadderTrial {
  name: string;
  kept: boolean;
  meanRmseDelta: number;
  bothFoldWins: number;
  sdRmseDelta: number;
  tStat: number;
  foldWins: number;
  coef: number;
  reason: string;
}

export interface LadderResult {
  kept: LadderTerm[];
  trials: LadderTrial[];
  placebo: LadderTrial;
  baseRmse: number;
  finalRmse: number;
}

type LadderFeature = (c: CompRow, ctx: LadderCtx) => number;
interface LadderCtx {
  /** log(catFactor) per category — the structural prior (see below). */
  catLogFactor: Map<string, number>;
  logTvlMean: number;
}

/** log(catFactor) for a category, or 0 (factor 1) for an unseen category. */
export function catLogFactor(ctx: LadderCtx, category: string | null): number {
  return ctx.catLogFactor.get(category ?? 'Other') ?? 0;
}

/**
 * Category factor (the v4 definition, now the structural prior).
 * peerMultiple = exp(median log(mcap/TVL) per category, shrunk toward the
 * global median log(mcap/TVL) with pseudo-count +5:
 * shrunk = (nc/(nc+5))*medLog + (5/(nc+5))*globalLog); catFactor =
 * clamp(peerMultiple/globalMultiple, 0.2, 5); the stored value is
 * log(max(0.05, catFactor)). Launch value is DEFINED as
 * curve + 1.0 x log(catFactor): the 1.0 is a prior, not a fitted term —
 * the fitted category effect does not generalise held-out (train-only
 * delta -0.153 to -0.212; leave-one-out -0.012, neutral; the full-data
 * +0.243 is leakage, since 10 of 25 comp categories are singletons and a
 * full-data factor contains the protocol's own ratio). For the FINAL
 * model the factor is computed from the full comps — that is the
 * definition of the model. For CV evaluation the factor is computed
 * TRAIN-ONLY (see ladderCv), so a fitted scaling can never leak.
 */
export function categoryLogFactors(comps: CompRow[]): Map<string, number> {
  const logRatios = comps.map((c) => c.logMcapWin - c.logTvl);
  const globalLog = median(logRatios);
  const byCat = new Map<string, number[]>();
  comps.forEach((c) => {
    const cat = c.p.category ?? 'Other';
    const arr = byCat.get(cat) ?? [];
    arr.push(c.logMcapWin - c.logTvl);
    byCat.set(cat, arr);
  });
  const out = new Map<string, number>();
  for (const [cat, ratios] of byCat) {
    const nc = ratios.length;
    const shrunk = (nc / (nc + 5)) * median(ratios) + (5 / (nc + 5)) * globalLog;
    const catFactor = clamp(Math.exp(shrunk - globalLog), 0.2, 5);
    out.set(cat, Math.log(Math.max(0.05, catFactor)));
  }
  return out;
}

const LADDER_CANDIDATES: { name: string; growthTerm: boolean; feat: LadderFeature }[] = [
  // catMultLog is NOT a term added to the curve: the base already contains
  // 1.0 x log(catFactor), so this candidate is the DEVIATION from the
  // prior — a fitted scaling whose contribution is (coef - 1.0) x
  // log(catFactor). In the CV fit below it enters as an add-on to the
  // base (curve + prior), so its fitted coefficient IS the deviation.
  { name: 'catMultLog', growthTerm: false, feat: (c, ctx) => catLogFactor(ctx, c.p.category) },
  { name: 'growthPos', growthTerm: true, feat: (c) => growthPos(c.p.change_7d) },
  { name: 'ageLog', growthTerm: false, feat: (c) => ageLog(c.age) / Math.log(366) },
  { name: 'chainLog', growthTerm: false, feat: (c) => Math.log(Math.max(1, c.p.chains.length)) },
  { name: 'logTVL2', growthTerm: false, feat: (c, ctx) => (c.logTvl - ctx.logTvlMean) * (c.logTvl - ctx.logTvlMean) },
  { name: 'growthWin50', growthTerm: true, feat: (c) => clamp(c.p.change_7d ?? 0, -50, 50) / 100 },
  { name: 'catMultXgrowthPos', growthTerm: true, feat: (c, ctx) => catLogFactor(ctx, c.p.category) * growthPos(c.p.change_7d) },
  { name: 'ageXgrowthPos', growthTerm: true, feat: (c) => (ageLog(c.age) / Math.log(366)) * growthPos(c.p.change_7d) },
];

/** Repeated 2-fold x5 CV of residual-RMSE for a candidate set (curve refit per fold).
 *  The BASE is curve + 1.0 x log(catFactor) (the structural prior): the
 *  residuals fitted here are logMcap minus that base, and the category
 *  factor for every fold is computed TRAIN-ONLY (from the fold's train
 *  comps), so a fitted catMultLog scaling can never leak a test
 *  protocol's own ratio. Returns the trial feature's train sd as well,
 *  so a catMultLog standardised coefficient can be reported as the total
 *  fitted category coefficient (1.0 + stdCoef/sd). */
function ladderCv(comps: CompRow[], curve: CurveFit, kept: { name: string; feat: LadderFeature }[], trial: { name: string; feat: LadderFeature } | null): { meanRmse: number; perFold: number[]; coef: number; trialSd: number } {
  const all = trial === null ? kept : [...kept, trial];
  const perFold: number[] = [];
  let coefSum = 0;
  let coefN = 0;
  let trialSdSum = 0;
  for (let rep = 0; rep < 5; rep++) {
    const order = shuffled(comps, mulberry32(SEED + 300 + rep));
    const half = Math.floor(order.length / 2);
    const folds: [CompRow[], CompRow[]][] = [[order.slice(0, half), order.slice(half)], [order.slice(half), order.slice(0, half)]];
    for (const [train, test] of folds) {
      const trainBeta = huberFit(train.map((c) => curveFeatures(c, curve.spec === 'augmented')), train.map((c) => c.logMcapWin));
      const trainCurve = train.map((c) => olsPredict(trainBeta, curveFeatures(c, curve.spec === 'augmented')));
      const ctx: LadderCtx = { catLogFactor: categoryLogFactors(train), logTvlMean: mean(train.map((c) => c.logTvl)) };
      const trainBase = train.map((c, i) => trainCurve[i]! + catLogFactor(ctx, c.p.category));
      const trainRes = train.map((c, i) => c.logMcapWin - trainBase[i]!);
      const featCols = all.map((f) => train.map((c) => f.feat(c, ctx)));
      const means = featCols.map((col) => mean(col));
      const sds = featCols.map((col) => Math.max(1e-9, sd(col)));
      const trainX = train.map((_, i) => all.map((__, j) => (featCols[j]![i]! - means[j]!) / sds[j]!));
      const beta = ols(trainX, trainRes);
      if (trial !== null) { coefSum += beta[beta.length - 1]!; coefN++; trialSdSum += sds[sds.length - 1]!; }
      const testCurve = test.map((c) => olsPredict(trainBeta, curveFeatures(c, curve.spec === 'augmented')));
      const testBase = test.map((c, i) => testCurve[i]! + catLogFactor(ctx, c.p.category));
      const testX = test.map((c) => all.map((f, j) => (f.feat(c, ctx) - means[j]!) / sds[j]!));
      const preds = test.map((c, i) => testBase[i]! + olsPredict(beta, testX[i]!));
      perFold.push(rmse(preds, test.map((c) => c.logMcapWin)));
    }
  }
  return { meanRmse: mean(perFold), perFold, coef: coefN > 0 ? coefSum / coefN : 0, trialSd: coefN > 0 ? trialSdSum / coefN : 0 };
}

export function fitLadder(comps: CompRow[], curve: CurveFit): LadderResult {
  const fullBeta = huberFit(comps.map((c) => curveFeatures(c, curve.spec === 'augmented')), comps.map((c) => c.logMcapWin));
  const fullCurve = comps.map((c) => olsPredict(fullBeta, curveFeatures(c, curve.spec === 'augmented')));
  // Full-comps factor: the FINAL model's prior (its definition, not a fit).
  const ctx: LadderCtx = { catLogFactor: categoryLogFactors(comps), logTvlMean: mean(comps.map((c) => c.logTvl)) };
  const base = ladderCv(comps, curve, [], null);
  const kept: LadderTerm[] = [];
  const keptFeats: { name: string; feat: LadderFeature }[] = [];
  const trials: LadderTrial[] = [];
  const remaining = [...LADDER_CANDIDATES];
  // Forward selection, one candidate at a time, in LADDER_CANDIDATES order:
  // every remaining candidate is tried against the kept set as it stands
  // (re-baselined after each keep), one trial row is recorded per
  // candidate, and a single failed candidate never stops the round — the
  // loop only ends when a whole round keeps nothing (max 3 rounds).
  // Kept rule (mean+t, uniform with odds): mean RMSE delta > 0.02 AND
  // t = mean/(sd/sqrt(10)) > 1.5 over the 10 folds AND the direction gate
  // (a growth term only with a non-negative coefficient). The old
  // both-folds-in->=3/5 rule is gone: per-fold noise exceeds the typical
  // delta, so that count had no power. bothFoldWins is still recorded,
  // descriptive only.
  for (let round = 0; round < 3 && remaining.length > 0; round++) {
    let current = ladderCv(comps, curve, keptFeats, null);
    let keptThisRound = false;
    for (const cand of [...remaining]) {
      const cv = ladderCv(comps, curve, keptFeats, cand);
      let both = 0;
      for (let rep = 0; rep < 5; rep++) {
        if (cv.perFold[rep * 2]! < current.perFold[rep * 2]! && cv.perFold[rep * 2 + 1]! < current.perFold[rep * 2 + 1]!) both++;
      }
      const stats = deltaStats(current.perFold, cv.perFold);
      const delta = stats.meanDelta;
      const growthOk = !cand.growthTerm || cv.coef >= 0;
      const passes = delta > 0.02 && stats.tStat > 1.5 && growthOk;
      const totalCoefNote = cand.name === 'catMultLog' && cv.trialSd > 0
        ? ` fitted total category coef ${(1 + cv.coef / cv.trialSd).toFixed(3)} (prior 1.0)`
        : '';
      trials.push({
        name: cand.name,
        kept: passes,
        meanRmseDelta: round4(delta),
        bothFoldWins: both,
        sdRmseDelta: round4(stats.sdDelta),
        tStat: round4(stats.tStat),
        foldWins: stats.foldWins,
        coef: round4(cv.coef),
        reason: `${!growthOk ? 'rejected: growth term with a negative coefficient (direction gate)' : delta <= 0.02 ? 'rejected: mean RMSE delta at or below the 0.02 materiality threshold' : stats.tStat <= 1.5 ? 'rejected: t <= 1.5 over 10 folds (mean too small for its fold noise)' : 'kept'} (round ${round + 1}; mean ${round4(delta)}, sd ${round4(stats.sdDelta)}, t ${round4(stats.tStat)}, ${stats.foldWins}/10 folds${totalCoefNote})`,
      });
      if (!passes) continue;
      kept.push({ name: cand.name, coef: 0, stdCoef: round4(cv.coef), meanRmseDelta: round4(delta), bothFoldWins: both, sdRmseDelta: round4(stats.sdDelta), tStat: round4(stats.tStat), foldWins: stats.foldWins });
      keptFeats.push({ name: cand.name, feat: cand.feat });
      remaining.splice(remaining.indexOf(cand), 1);
      keptThisRound = true;
      // The kept set changed: re-baseline the next candidate against it.
      current = ladderCv(comps, curve, keptFeats, null);
    }
    if (!keptThisRound) break;
  }
  // Final coefficients on all comps: OLS on residuals from the BASE
  // (curve + 1.0 x log(catFactor)), standardised features.
  const res = comps.map((c, i) => c.logMcapWin - (fullCurve[i]! + catLogFactor(ctx, c.p.category)));
  if (keptFeats.length > 0) {
    const cols = keptFeats.map((f) => comps.map((c) => f.feat(c, ctx)));
    const means = cols.map((col) => mean(col));
    const sds = cols.map((col) => Math.max(1e-9, sd(col)));
    const x = comps.map((_, i) => keptFeats.map((__, j) => (cols[j]![i]! - means[j]!) / sds[j]!));
    const beta = ols(x, res);
    kept.forEach((t, j) => {
      // For catMultLog, coef is the TOTAL fitted category coefficient:
      // 1.0 (prior) + stdCoef/sd(logFactor) (fitted deviation). Scoring
      // uses (coef - 1.0) x log(catFactor) for that term.
      t.coef = t.name === 'catMultLog'
        ? round4(1 + beta[j + 1]! / sds[j]!)
        : round4(beta[j + 1]! * sds[j]!);
      // Scoring uses the standardised coefficient from this full fit.
      t.stdCoef = round4(beta[j + 1]!);
    });
    ladderStdCache.set('v5', { means, sds });
  }
  const finalCv = ladderCv(comps, curve, keptFeats, null);
  // Placebo negative control: slug length, same CV, never a keeping candidate.
  const placeboFeat: LadderFeature = (c) => c.p.slug.length;
  const placeboCv = ladderCv(comps, curve, keptFeats, { name: 'slugLength', feat: placeboFeat });
  const placeboCurrent = finalCv;
  let placeboBoth = 0;
  for (let rep = 0; rep < 5; rep++) {
    if (placeboCv.perFold[rep * 2]! < placeboCurrent.perFold[rep * 2]! && placeboCv.perFold[rep * 2 + 1]! < placeboCurrent.perFold[rep * 2 + 1]!) placeboBoth++;
  }
  const placeboStats = deltaStats(placeboCurrent.perFold, placeboCv.perFold);
  const placeboDelta = placeboStats.meanDelta;
  const placebo: LadderTrial = {
    name: 'slugLength (placebo)',
    kept: false,
    meanRmseDelta: round4(placeboDelta),
    bothFoldWins: placeboBoth,
    sdRmseDelta: round4(placeboStats.sdDelta),
    tStat: round4(placeboStats.tStat),
    foldWins: placeboStats.foldWins,
    coef: round4(placeboCv.coef),
    reason: 'placebo negative control: never kept, whatever it scores',
  };
  return { kept, trials, placebo, baseRmse: base.meanRmse, finalRmse: finalCv.meanRmse };
}

// Standardisation used by the final ladder fit, cached for scoring.
const ladderStdCache = new Map<string, { means: number[]; sds: number[] }>();

export function ladderValue(
  p: SnapshotProtocol,
  asOf: string,
  curvePred: number,
  ladder: LadderResult,
  comps: CompRow[],
  curve: CurveFit,
): { launch: number; logLaunch: number; terms: Record<string, number> } {
  const c: CompRow = { p, age: ageDays(asOf, p.listed_at), logTvl: Math.log(Math.max(1, p.tvl_usd)), logMcap: 0, logMcapWin: 0 };
  // Category log-factors come from the full comps, cached by buildRadar.
  const ctx: LadderCtx = { catLogFactor: ladderCatLogFactor, logTvlMean: curve.logTvlMean };
  const std = ladderStdCache.get('v5');
  const terms: Record<string, number> = {};
  // BASE (the definition of launch value): curve + 1.0 x log(catFactor).
  let logLaunch = curvePred + catLogFactor(ctx, p.category);
  ladder.kept.forEach((t, j) => {
    const cand = LADDER_CANDIDATES.find((x) => x.name === t.name);
    if (!cand) return;
    const raw = cand.feat(c, ctx);
    if (t.name === 'catMultLog') {
      // Fitted scaling as a replacement for the 1.0 prior: the
      // contribution is (total fitted coef - 1.0) x log(catFactor).
      // (The CV test of this term used the standardised form, which is
      // the same deviation up to the common mean-centring constant.)
      const contrib = (t.coef - 1) * raw;
      terms[t.name] = round4(contrib);
      logLaunch += contrib;
      return;
    }
    const z = std ? (raw - std.means[j]!) / std.sds[j]! : raw;
    // The final ladder fit was OLS on standardised features, so the log-space
    // contribution of a kept term is its standardised coefficient times z.
    const contrib = t.stdCoef * z;
    terms[t.name] = round4(contrib);
    logLaunch += contrib;
  });
  return { launch: Math.exp(logLaunch), logLaunch, terms };
}

export let ladderCatLogFactor: Map<string, number> = new Map();
export function setLadderCatLogFactor(m: Map<string, number>): void {
  ladderCatLogFactor = m;
}

// ---------------------------------------------------------------- token odds
//
// Target: P(records a token) over all 758 protocols. This is a PROXY for
// launch likelihood, and the proxy is biased: in the cross-section, old
// protocols usually already record a token, so a naive age term rewards
// being old — but a pre-token protocol that is old has survived years
// WITHOUT launching, which points the other way. The fix, applied here:
//   * ageLog is NOT a candidate (cross-sectional age confounds "already
//     launched" with "will launch"; age still enters launch value, where
//     its sign is validated held-out by the ladder);
//   * missAge is NOT a candidate (a missing listed_at must never buy odds);
//   * every growth term uses only the positive part, max(0, growth), and
//     is kept only with a non-negative coefficient — a shrinking protocol
//     never scores higher odds than the same protocol growing.
// Selection: greedy forward on Brier, repeated 2-fold x5; a term is kept
// only when its mean Brier delta over the 10 folds beats the 0.002
// materiality threshold AND t = mean/(sd/sqrt(10)) > 1.5 AND the
// direction gate passes (a growth term only with a non-negative
// coefficient). The old both-folds-in->=3/5 rule is gone — per-fold Brier
// noise (~0.011) exceeds the typical real delta (0.003-0.009), so that
// count had no power. Calibration is Platt on out-of-fold predictions.
// Growth is NEGATIVE in this data, robustly (standardised logistic
// coefficient -0.35 alone, -0.42 with the category rate, -0.25 with age,
// -0.27 with the full set; controlling for age does not reverse it), so
// the direction gate correctly rejects growth terms — they are recorded
// as rejected, not silently dropped.

export interface OddsTerm {
  name: string;
  coef: number;
  stdCoef: number;
  sign: string;
}

export interface OddsTrial {
  name: string;
  kept: boolean;
  meanBrierDelta: number;
  bothFoldWins: number;
  sdBrierDelta: number;
  tStat: number;
  foldWins: number;
  coef: number;
  reason: string;
}

export interface OddsResult {
  kept: OddsTerm[];
  trials: OddsTrial[];
  aucHeldOut: number;
  brierHeldOut: number;
  brierBase: number;
  brierPlatt: number;
  plattA: number;
  plattB: number;
  blendKept: boolean;
  blendW: number;
  blendReason: string;
  /** AUC/Brier of the odds the board ACTUALLY uses (blend if kept,
   *  otherwise the Platt-calibrated logistic): full-fit on all 758
   *  protocols (descriptive) and held-out (out-of-fold). These are the
   *  numbers the dashboard card and model table show — never the
   *  empty-logistic 0.5/0.249. */
  aucBoard: number;
  brierBoard: number;
  aucBoardHeldOut: number;
  brierBoardHeldOut: number;
  excluded: { name: string; reason: string }[];
}

interface OddsRow {
  p: SnapshotProtocol;
  y: number;
  age: number | null;
  logTvl: number;
}

type OddsFeature = (r: OddsRow, ctx: OddsCtx) => number;
interface OddsCtx {
  catRate: Map<string, number>;
  globalRate: number;
  catRank: Map<string, number>;
}

const ODDS_CANDIDATES: { name: string; growthTerm: boolean; feat: OddsFeature }[] = [
  { name: 'catTokenRate', growthTerm: false, feat: (r, ctx) => ctx.catRate.get(r.p.category ?? 'Other') ?? ctx.globalRate },
  { name: 'logTVL', growthTerm: false, feat: (r) => r.logTvl },
  { name: 'growthPos', growthTerm: true, feat: (r) => growthPos(r.p.change_7d) },
  { name: 'catTvlRank', growthTerm: false, feat: (r, ctx) => ctx.catRank.get(r.p.slug) ?? 0.5 },
  { name: 'chainLog', growthTerm: false, feat: (r) => Math.log(Math.max(1, r.p.chains.length)) },
  { name: 'growthXlogTVL', growthTerm: true, feat: (r) => growthPos(r.p.change_7d) * r.logTvl },
];

export function oddsContext(rows: OddsRow[]): OddsCtx {
  const globalRate = mean(rows.map((r) => r.y));
  const byCat = new Map<string, { k: number; n: number }>();
  for (const r of rows) {
    const cat = r.p.category ?? 'Other';
    const e = byCat.get(cat) ?? { k: 0, n: 0 };
    e.k += r.y; e.n += 1;
    byCat.set(cat, e);
  }
  const catRate = new Map<string, number>();
  for (const [cat, e] of byCat) catRate.set(cat, (e.k + 2 * globalRate) / (e.n + 2));
  // TVL rank inside the category: 1 = the category's largest TVL.
  const catRank = new Map<string, number>();
  const byCatRows = new Map<string, OddsRow[]>();
  for (const r of rows) {
    const cat = r.p.category ?? 'Other';
    const arr = byCatRows.get(cat) ?? [];
    arr.push(r);
    byCatRows.set(cat, arr);
  }
  for (const arr of byCatRows.values()) {
    const sorted = [...arr].sort((a, b) => b.logTvl - a.logTvl);
    sorted.forEach((r, i) => catRank.set(r.p.slug, arr.length <= 1 ? 0.5 : 1 - i / (arr.length - 1)));
  }
  return { catRate, globalRate, catRank };
}

function oddsFeatures(rows: OddsRow[], ctx: OddsCtx, feats: { feat: OddsFeature }[]): number[][] {
  return rows.map((r) => feats.map((f) => f.feat(r, ctx)));
}

interface OddsCvOut { meanBrier: number; perFold: number[]; coef: number; auc: number }

/** Repeated 2-fold x5 CV of a logistic odds model over a feature set.
 *  The fold split is identical on every call (the shuffle for repeat r is
 *  seeded SEED+500+r), so per-fold current-vs-trial comparisons are paired:
 *  perFold[2r] and perFold[2r+1] are the two folds of repeat r in both
 *  calls, and deltaStats(current.perFold, trial.perFold) is a paired
 *  mean+t test over the 10 folds. */
function oddsCv(rows: OddsRow[], kept: { name: string; feat: OddsFeature }[], trial: { name: string; feat: OddsFeature } | null): OddsCvOut {
  const all = trial === null ? kept : [...kept, trial];
  const perFold: number[] = [];
  const aucs: number[] = [];
  let coefSum = 0;
  let coefN = 0;
  for (let rep = 0; rep < 5; rep++) {
    const order = shuffled(rows, mulberry32(SEED + 500 + rep));
    const half = Math.floor(order.length / 2);
    const folds: [OddsRow[], OddsRow[]][] = [[order.slice(0, half), order.slice(half)], [order.slice(half), order.slice(0, half)]];
    for (const [train, test] of folds) {
      const ctx = oddsContext(train);
      const cols = oddsFeatures(train, ctx, all);
      const means = all.map((_, j) => mean(cols.map((r) => r[j]!)));
      const sds = all.map((_, j) => Math.max(1e-9, sd(cols.map((r) => r[j]!))));
      const trainX = cols.map((r) => r.map((v, j) => (v - means[j]!) / sds[j]!));
      const beta = all.length === 0 ? [Math.log((mean(train.map((r) => r.y)) + 1e-6) / (1 - mean(train.map((r) => r.y)) + 1e-6))] : logisticFit(trainX, train.map((r) => r.y));
      if (trial !== null && all.length > 0) { coefSum += beta[beta.length - 1]!; coefN++; }
      const testCtx = oddsContext(train);
      const testX = oddsFeatures(test, testCtx, all).map((r) => r.map((v, j) => (v - means[j]!) / sds[j]!));
      const preds = testX.map((r) => sigmoid(olsPredict(beta, r)));
      perFold.push(brier(preds, test.map((r) => r.y)));
      aucs.push(auc(preds, test.map((r) => r.y)));
    }
  }
  return { meanBrier: mean(perFold), perFold, coef: coefN > 0 ? coefSum / coefN : 0, auc: mean(aucs) };
}

/** Platt calibration (a + b * logit) fitted by Newton on out-of-fold logits. */
export function plattFit(oofLogits: number[], y: number[]): { a: number; b: number } {
  let a = 0;
  let b = 1;
  for (let it = 0; it < 100; it++) {
    let ga = 0; let gb = 0; let haa = 0; let hab = 0; let hbb = 0;
    for (let i = 0; i < y.length; i++) {
      const p = clamp(sigmoid(a + b * oofLogits[i]!), 1e-9, 1 - 1e-9);
      const d = y[i]! - p;
      const w = p * (1 - p);
      ga += d; gb += d * oofLogits[i]!;
      haa += w; hab += w * oofLogits[i]!; hbb += w * oofLogits[i]! * oofLogits[i]!;
    }
    const det = haa * hbb - hab * hab;
    if (Math.abs(det) < 1e-12) break;
    const da = (hbb * ga - hab * gb) / det;
    const db = (haa * gb - hab * ga) / det;
    a += da; b += db;
    if (Math.abs(da) < 1e-9 && Math.abs(db) < 1e-9) break;
  }
  return { a, b };
}

export function fitOdds(snapshot: Snapshot): { odds: OddsResult; predict: (p: SnapshotProtocol) => { raw: number; calibrated: number; peerRate: number } } {
  const rows: OddsRow[] = snapshot.protocols.map((p) => ({
    p,
    y: recordsToken(p) ? 1 : 0,
    age: ageDays(snapshot.as_of, p.listed_at),
    logTvl: Math.log(Math.max(1, p.tvl_usd)),
  }));
  const baseRate = mean(rows.map((r) => r.y));
  const brierBase = mean(rows.map((r) => (baseRate - r.y) * (baseRate - r.y)));
  const baseCv = oddsCv(rows, [], null);
  const kept: OddsTerm[] = [];
  const keptFeats: { name: string; feat: OddsFeature }[] = [];
  const trials: OddsTrial[] = [];
  const remaining = [...ODDS_CANDIDATES];
  // Forward selection, one candidate at a time, in ODDS_CANDIDATES order —
  // the same per-candidate loop as fitLadder. Kept rule (mean+t, uniform
  // with the ladder): mean Brier delta > 0.002 AND t > 1.5 over the 10
  // folds AND the direction gate (a growth term only with a non-negative
  // coefficient). The old both-folds-in->=3/5 rule is gone: per-fold
  // Brier noise (~0.011) exceeds the typical real delta (0.003-0.009),
  // so that count had no power — the category peer rate's real +0.0087
  // won both folds in only 2 of 5 repeats. bothFoldWins is still
  // recorded, descriptive only.
  for (let round = 0; round < 4 && remaining.length > 0; round++) {
    let current = oddsCv(rows, keptFeats, null);
    let keptThisRound = false;
    for (const cand of [...remaining]) {
      const cv = oddsCv(rows, keptFeats, cand);
      let both = 0;
      for (let rep = 0; rep < 5; rep++) {
        if (cv.perFold[rep * 2]! < current.perFold[rep * 2]! && cv.perFold[rep * 2 + 1]! < current.perFold[rep * 2 + 1]!) both++;
      }
      const stats = deltaStats(current.perFold, cv.perFold);
      const delta = stats.meanDelta;
      const growthOk = !cand.growthTerm || cv.coef >= 0;
      const passes = delta > 0.002 && stats.tStat > 1.5 && growthOk;
      trials.push({
        name: cand.name,
        kept: passes,
        meanBrierDelta: round4(delta),
        bothFoldWins: both,
        sdBrierDelta: round4(stats.sdDelta),
        tStat: round4(stats.tStat),
        foldWins: stats.foldWins,
        coef: round4(cv.coef),
        reason: `${!growthOk ? 'rejected: growth term with a negative coefficient (direction gate)' : delta <= 0.002 ? 'rejected: mean Brier delta at or below the 0.002 materiality threshold' : stats.tStat <= 1.5 ? 'rejected: t <= 1.5 over 10 folds (mean too small for its fold noise)' : 'kept'} (round ${round + 1}; mean ${round4(delta)}, sd ${round4(stats.sdDelta)}, t ${round4(stats.tStat)}, ${stats.foldWins}/10 folds)`,
      });
      if (!passes) continue;
      kept.push({ name: cand.name, coef: 0, stdCoef: round4(cv.coef), sign: cv.coef >= 0 ? '+' : '-' });
      keptFeats.push({ name: cand.name, feat: cand.feat });
      remaining.splice(remaining.indexOf(cand), 1);
      keptThisRound = true;
      // The kept set changed: re-baseline the next candidate against it.
      current = oddsCv(rows, keptFeats, null);
    }
    if (!keptThisRound) break;
  }
  const finalCv = oddsCv(rows, keptFeats, null);
  // Out-of-fold predictions (repeat 0's two folds, plus the other repeats
  // averaged): used only to fit the Platt recalibration — and, with the
  // train-fold peer rate recorded alongside, to score the held-out odds
  // the board actually uses (Platt + blend).
  const oofSum = new Map<string, number>();
  const oofN = new Map<string, number>();
  const oofPeerSum = new Map<string, number>();
  const oofPeerN = new Map<string, number>();
  for (let rep = 0; rep < 5; rep++) {
    const order = shuffled(rows, mulberry32(SEED + 500 + rep));
    const half = Math.floor(order.length / 2);
    const folds: [OddsRow[], OddsRow[]][] = [[order.slice(0, half), order.slice(half)], [order.slice(half), order.slice(0, half)]];
    for (const [train, test] of folds) {
      const ctx = oddsContext(train);
      const cols = oddsFeatures(train, ctx, keptFeats);
      const means = keptFeats.map((_, j) => mean(cols.map((r) => r[j]!)));
      const sds = keptFeats.map((_, j) => Math.max(1e-9, sd(cols.map((r) => r[j]!))));
      const trainX = cols.map((r) => r.map((v, j) => (v - means[j]!) / sds[j]!));
      const beta = keptFeats.length === 0 ? [Math.log((baseRate + 1e-6) / (1 - baseRate + 1e-6))] : logisticFit(trainX, train.map((r) => r.y));
      const testX = oddsFeatures(test, ctx, keptFeats).map((r) => r.map((v, j) => (v - means[j]!) / sds[j]!));
      test.forEach((r, i) => {
        const logit = olsPredict(beta, testX[i]!);
        oofSum.set(r.p.slug, (oofSum.get(r.p.slug) ?? 0) + logit);
        oofN.set(r.p.slug, (oofN.get(r.p.slug) ?? 0) + 1);
        const peer = ctx.catRate.get(r.p.category ?? 'Other') ?? ctx.globalRate;
        oofPeerSum.set(r.p.slug, (oofPeerSum.get(r.p.slug) ?? 0) + peer);
        oofPeerN.set(r.p.slug, (oofPeerN.get(r.p.slug) ?? 0) + 1);
      });
    }
  }
  const oofLogits = rows.map((r) => (oofSum.get(r.p.slug) ?? 0) / Math.max(1, oofN.get(r.p.slug) ?? 1));
  const oofRaw = oofLogits.map((l) => sigmoid(l));
  const platt = plattFit(oofLogits, rows.map((r) => r.y));
  const oofCal = oofLogits.map((l) => sigmoid(platt.a + platt.b * l));
  const brierPlatt = brier(oofCal, rows.map((r) => r.y));
  // Blend trial (nested split): logistic vs category peer rate.
  const fullCtx = oddsContext(rows);
  const fullCols = oddsFeatures(rows, fullCtx, keptFeats);
  const fullMeans = keptFeats.map((_, j) => mean(fullCols.map((r) => r[j]!)));
  const fullSds = keptFeats.map((_, j) => Math.max(1e-9, sd(fullCols.map((r) => r[j]!))));
  const fullX = fullCols.map((r) => r.map((v, j) => (v - fullMeans[j]!) / fullSds[j]!));
  const fullBeta = keptFeats.length === 0 ? [Math.log((baseRate + 1e-6) / (1 - baseRate + 1e-6))] : logisticFit(fullX, rows.map((r) => r.y));
  kept.forEach((t, j) => {
    t.coef = round4(fullBeta[j + 1]! * fullSds[j]!);
    t.stdCoef = round4(fullBeta[j + 1]!);
    t.sign = fullBeta[j + 1]! >= 0 ? '+' : '-';
  });
  let blendW = 1;
  let blendKept = false;
  let blendReason = 'rejected: blend did not beat the Platt-calibrated logistic on both halves of the nested split';
  {
    const order = shuffled(rows, mulberry32(SEED + 700));
    const half = Math.floor(order.length / 2);
    const halves: [OddsRow[], OddsRow[]][] = [[order.slice(0, half), order.slice(half)], [order.slice(half), order.slice(0, half)]];
    const gains: number[] = [];
    let wSum = 0;
    for (const [train, test] of halves) {
      const ctx = oddsContext(train);
      const cols = oddsFeatures(train, ctx, keptFeats);
      const means = keptFeats.map((_, j) => mean(cols.map((r) => r[j]!)));
      const sds = keptFeats.map((_, j) => Math.max(1e-9, sd(cols.map((r) => r[j]!))));
      const trainX = cols.map((r) => r.map((v, j) => (v - means[j]!) / sds[j]!));
      const beta = keptFeats.length === 0 ? [Math.log((mean(train.map((r) => r.y)) + 1e-6) / (1 - mean(train.map((r) => r.y)) + 1e-6))] : logisticFit(trainX, train.map((r) => r.y));
      const testX = oddsFeatures(test, ctx, keptFeats).map((r) => r.map((v, j) => (v - means[j]!) / sds[j]!));
      const logPred = testX.map((r) => sigmoid(olsPredict(beta, r)));
      const peerPred = test.map((r) => ctx.catRate.get(r.p.category ?? 'Other') ?? ctx.globalRate);
      const baseB = brier(logPred, test.map((r) => r.y));
      let bestW = 1;
      let bestB = baseB;
      for (let w = 0; w <= 1.0001; w += 0.05) {
        const blended = logPred.map((p, i) => w * p + (1 - w) * peerPred[i]!);
        const b = brier(blended, test.map((r) => r.y));
        if (b < bestB) { bestB = b; bestW = w; }
      }
      gains.push(baseB - bestB);
      wSum += bestW;
    }
    if (gains[0]! > 0 && gains[1]! > 0) {
      blendKept = true;
      blendW = round2(wSum / 2);
      blendReason = `kept: blend weight ${blendW} improved Brier on both nested halves`;
    }
  }
  void oofRaw;
  void baseCv;
  const predict = (p: SnapshotProtocol): { raw: number; calibrated: number; peerRate: number } => {
    const r: OddsRow = { p, y: 0, age: ageDays(snapshot.as_of, p.listed_at), logTvl: Math.log(Math.max(1, p.tvl_usd)) };
    const feats = keptFeats.map((f) => f.feat(r, fullCtx));
    const x = feats.map((v, j) => (v - fullMeans[j]!) / fullSds[j]!);
    const logit = olsPredict(fullBeta, x);
    const raw = sigmoid(logit);
    let calibrated = sigmoid(platt.a + platt.b * logit);
    const peerRate = fullCtx.catRate.get(p.category ?? 'Other') ?? fullCtx.globalRate;
    if (blendKept) calibrated = blendW * calibrated + (1 - blendW) * peerRate;
    return { raw: round4(raw), calibrated: round4(clamp(calibrated, 0.001, 0.999)), peerRate: round4(peerRate) };
  };
  // Metrics for the odds the board ACTUALLY uses (predict: Platt +
  // blend if kept). Full-fit is descriptive (fitted on all 758); the
  // held-out numbers are out-of-fold (Platt fitted on the same OOF
  // logits, blend weight from the nested split — the blend's OOF peer
  // rate is the train-fold rate, averaged per protocol).
  const yAll = rows.map((r) => r.y);
  const boardFull = rows.map((r) => predict(r.p).calibrated);
  const oofPeer = rows.map((r) => (oofPeerSum.get(r.p.slug) ?? 0) / Math.max(1, oofPeerN.get(r.p.slug) ?? 1));
  const oofBoard = oofCal.map((p, i) => (blendKept ? blendW * p + (1 - blendW) * oofPeer[i]! : p));
  const odds: OddsResult = {
    kept,
    trials,
    aucHeldOut: round4(finalCv.auc),
    brierHeldOut: round4(finalCv.meanBrier),
    brierBase: round4(brierBase),
    brierPlatt: round4(brierPlatt),
    plattA: round4(platt.a),
    plattB: round4(platt.b),
    blendKept,
    blendW,
    blendReason,
    aucBoard: round4(auc(boardFull, yAll)),
    brierBoard: round4(brier(boardFull, yAll)),
    aucBoardHeldOut: round4(auc(oofBoard, yAll)),
    brierBoardHeldOut: round4(brier(oofBoard, yAll)),
    excluded: [
      { name: 'ageLog', reason: 'excluded: cross-sectional age rewards already-launched protocols; for a pre-token protocol, age without a token is evidence against launching, so the term would point the wrong way on the board' },
      { name: 'missAge', reason: 'excluded: a missing listed_at must never buy odds; no blind bonus for missing data' },
    ],
  };
  return { odds, predict };
}

// ---------------------------------------------------------------- bootstrap ranges

export interface RangeResult {
  z: number;
  coverage: number;
  medianRatio: number;
  medianRankWidth: number;
}

/**
 * 200 bootstrap resamples of the comps, refitting curve + kept ladder terms.
 * Each resample re-ranks the board by IMPLIED value — resampled launch x
 * the row's (fixed) calibrated odds — because the board itself ranks by
 * implied value. Ranking resamples by launch alone was the run-1 bug, and
 * it had two parts. First, centring: the P10-P90 band was centred on the
 * launch rank, not the point rank, so it landed on a different rank
 * altogether. Second, degeneracy: with a base curve and no kept ladder
 * term the resampled launch is a strictly monotone function of ln(TVL)
 * (one feature, positive slope), so all 200 resamples produced the
 * identical ordering and every rank range collapsed to a single value —
 * the TVL rank. The fixed per-row odds offset breaks that monotonicity,
 * so near-tied rows flip across resamples and the ranges gain real width;
 * kept ladder terms add further per-row variation when present, and the
 * category prior in the base (curve + log(catFactor)) already varies
 * launch by category. The odds
 * are held fixed here because the odds model is fitted on all 758
 * protocols, not on the comps being resampled.
 * The P25-P75 band is exp(logLaunch ± z * sd_row), where sd_row combines
 * the bootstrap fit spread and the curve's residual sigma in quadrature
 * (sqrt(a^2 + b^2)) — the standard prediction-interval construction, not a
 * multiplicative stack of the same uncertainty — and z is calibrated on
 * held-out comps so the band covers the true market cap about 50% of the
 * time. P25-P75 IS a 50% interval by definition, so calibrating it to
 * 58-65% was over-coverage that inflated the band ratio; the 50%
 * nominal target gives a median ratio near 10-11x at the current sigma.
 *
 * Audit note (band width): the quadrature is honest — the bootstrap fit
 * spread and the residual scatter are different components, and no
 * component is counted twice. The band ratio is therefore set by the
 * held-out error quantile itself. Narrowing the band honestly needs a
 * better model, not a smaller z or sigma — the construction (quadrature)
 * is unchanged, only z's calibration target moved to the 50% nominal
 * value, and the ratio is reported as measured.
 */
export function bootstrapRanges(
  board: { slug: string; logLaunch: number; odds: number }[],
  comps: CompRow[],
  curve: CurveFit,
  ladder: LadderResult,
  snapshot: Snapshot,
): { rankLo: Map<string, number>; rankHi: Map<string, number>; impLo: Map<string, number>; impHi: Map<string, number>; range: RangeResult } {
  const rng = mulberry32(SEED + 900);
  const n = board.length;
  const ranks: number[][] = board.map(() => []);
  const logLaunches: number[][] = board.map(() => []);
  const boardBySlug = new Map(board.map((b, i) => [b.slug, i]));
  const protoBySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  // Fixed full-data category ctx for the whole bootstrap: the category
  // factor is a structural prior (coefficient 1.0, not a fitted term),
  // so it is held fixed across resamples and only the size curve (plus
  // the kept ladder coefficients, on fixed-ctx features) is refit —
  // persis v4: "200 seeded resamples refit the size curve". Recomputing
  // the factor per resample let the 10 singleton categories swing it
  // wildly and randomised the ranks — sampling noise in the factor, not
  // ranking uncertainty. Total predictive uncertainty is already in the
  // P25–P75 band (quadrature: bootstrap fit spread + residual sigma),
  // so the rank ranges measure sensitivity to the curve fit.
  const fixedCtx: LadderCtx = { catLogFactor: categoryLogFactors(comps), logTvlMean: mean(comps.map((c) => c.logTvl)) };
  for (let b = 0; b < 200; b++) {
    const sample: CompRow[] = [];
    for (let i = 0; i < comps.length; i++) sample.push(comps[Math.floor(rng() * comps.length)]!);
    const beta = huberFit(sample.map((c) => curveFeatures(c, curve.spec === 'augmented')), sample.map((c) => c.logMcapWin));
    const sampleCurve = sample.map((c) => olsPredict(beta, curveFeatures(c, curve.spec === 'augmented')));
    // Refit kept ladder terms on the resample's residuals from the BASE
    // (curve + 1.0 x log(catFactor)).
    let ladderBeta: number[] = [];
    let ladderMeans: number[] = [];
    let ladderSds: number[] = [];
    if (ladder.kept.length > 0) {
      const res = sample.map((c, i) => c.logMcapWin - (sampleCurve[i]! + catLogFactor(fixedCtx, c.p.category)));
      const cols = ladder.kept.map((t) => {
        const cand = LADDER_CANDIDATES.find((x) => x.name === t.name);
        return sample.map((c) => (cand ? cand.feat(c, fixedCtx) : 0));
      });
      ladderMeans = cols.map((col) => mean(col));
      ladderSds = cols.map((col) => Math.max(1e-9, sd(col)));
      const x = sample.map((_, i) => cols.map((col, j) => (col[i]! - ladderMeans[j]!) / ladderSds[j]!));
      ladderBeta = ols(x, res);
    }
    const scored = board.map((row) => {
      const p = protoBySlug.get(row.slug)!;
      const c: CompRow = { p, age: ageDays(snapshot.as_of, p.listed_at), logTvl: Math.log(Math.max(1, p.tvl_usd)), logMcap: 0, logMcapWin: 0 };
      let ll = olsPredict(beta, curveFeatures(c, curve.spec === 'augmented')) + catLogFactor(fixedCtx, p.category);
      ladder.kept.forEach((t, j) => {
        const cand = LADDER_CANDIDATES.find((x) => x.name === t.name);
        if (!cand) return;
        const raw = cand.feat(c, fixedCtx);
        if (t.name === 'catMultLog') {
          // Fitted scaling vs the 1.0 prior: (total coef - 1) x logFactor,
          // with the total coef from this resample's refit.
          ll += (ladderBeta[j + 1]! / ladderSds[j]!) * raw;
          return;
        }
        ll += ladderBeta[j + 1]! * ((raw - ladderMeans[j]!) / ladderSds[j]!);
      });
      // Rank the resample by implied value, not launch alone: the board
      // ranks by launch x odds, and the odds are fixed per row in this
      // bootstrap (see the doc comment above for why launch-only ranking
      // collapsed every range to a single value).
      const logImplied = ll + Math.log(Math.max(1e-9, row.odds));
      return { slug: row.slug, logLaunch: ll, logImplied };
    });
    const order = [...scored].sort((a, c2) => c2.logImplied - a.logImplied || (a.slug < c2.slug ? -1 : 1));
    order.forEach((s, i) => {
      const idx = boardBySlug.get(s.slug)!;
      ranks[idx]!.push(i + 1);
      logLaunches[idx]!.push(s.logLaunch);
    });
  }
  // Calibrate z on held-out comps: split comps in half, fit on one half,
  // band the other half's true log mcap with exp(pred ± z * sd_combined),
  // where sd_combined adds the bootstrap fit spread and the curve's
  // residual sigma IN QUADRATURE (sqrt(a^2 + b^2)) — the standard
  // prediction-interval construction, not a multiplicative stack of the
  // same uncertainty.
  const medianBootSd = median(logLaunches.map((arr) => sd(arr)));
  const combinedSd = Math.sqrt(medianBootSd * medianBootSd + curve.sigma * curve.sigma);
  let bestZ = 0.9;
  let bestCov = 0;
  {
    const order = shuffled(comps, mulberry32(SEED + 1100));
    const half = Math.floor(order.length / 2);
    const train = order.slice(0, half);
    const test = order.slice(half);
    const beta = huberFit(train.map((c) => curveFeatures(c, curve.spec === 'augmented')), train.map((c) => c.logMcapWin));
    const trainCurve = train.map((c) => olsPredict(beta, curveFeatures(c, curve.spec === 'augmented')));
    const ctx: LadderCtx = { catLogFactor: categoryLogFactors(train), logTvlMean: mean(train.map((c) => c.logTvl)) };
    const testPred = test.map((c) => {
      let ll = olsPredict(beta, curveFeatures(c, curve.spec === 'augmented')) + catLogFactor(ctx, c.p.category);
      // Ladder kept terms at their full-fit coefficients.
      ladder.kept.forEach((t, j) => {
        const cand = LADDER_CANDIDATES.find((x) => x.name === t.name);
        if (!cand) return;
        const std = ladderStdCache.get('v5');
        const raw = cand.feat(c, ctx);
        if (t.name === 'catMultLog') {
          ll += (t.coef - 1) * raw;
          return;
        }
        ll += t.stdCoef * (std ? (raw - std.means[j]!) / std.sds[j]! : raw);
      });
      return ll;
    });
    // Calibrate z to the 50% NOMINAL coverage of a P25-P75 interval:
    // pick the z whose held-out coverage is closest to 0.50. The
    // construction (quadrature) is unchanged; only the target moved.
    for (let z = 0.4; z <= 2.001; z += 0.05) {
      const cov = mean(test.map((c, i) => Math.abs(c.logMcapWin - testPred[i]!) <= z * combinedSd ? 1 : 0));
      if (Math.abs(cov - 0.5) < Math.abs(bestCov - 0.5)) { bestZ = round2(z); bestCov = cov; }
    }
    if (bestCov === 0) {
      // Fall back to the z whose coverage is closest to 0.50.
      let bestDiff = Infinity;
      for (let z = 0.4; z <= 2.001; z += 0.05) {
        const cov = mean(test.map((c, i) => Math.abs(c.logMcapWin - testPred[i]!) <= z * combinedSd ? 1 : 0));
        if (Math.abs(cov - 0.5) < bestDiff) { bestDiff = Math.abs(cov - 0.5); bestZ = round2(z); bestCov = cov; }
      }
    }
  }
  const rankLo = new Map<string, number>();
  const rankHi = new Map<string, number>();
  const impLo = new Map<string, number>();
  const impHi = new Map<string, number>();
  const ratios: number[] = [];
  const rankWidths: number[] = [];
  board.forEach((row, i) => {
    const rSorted = [...ranks[i]!].sort((a, b) => a - b);
    rankLo.set(row.slug, Math.max(1, Math.round(quantile(rSorted, 0.1))));
    rankHi.set(row.slug, Math.min(n, Math.round(quantile(rSorted, 0.9))));
    rankWidths.push((rankHi.get(row.slug) ?? 0) - (rankLo.get(row.slug) ?? 0));
    const rowSd = Math.sqrt(sd(logLaunches[i]!) * sd(logLaunches[i]!) + curve.sigma * curve.sigma);
    const lo = Math.exp(row.logLaunch - bestZ * rowSd);
    const hi = Math.exp(row.logLaunch + bestZ * rowSd);
    impLo.set(row.slug, Math.max(1, Math.round(lo)));
    impHi.set(row.slug, Math.max(1, Math.round(hi)));
    ratios.push(hi / Math.max(1, lo));
  });
  return {
    rankLo, rankHi, impLo, impHi,
    range: { z: bestZ, coverage: round4(bestCov), medianRatio: round2(median(ratios)), medianRankWidth: round2(median(rankWidths)) },
  };
}

// ---------------------------------------------------------------- farm economics

const GAS_USD: Record<string, number> = {
  Ethereum: 4.5, 'Arbitrum One': 0.35, Base: 0.15, Optimism: 0.3, 'BNB Chain': 0.25,
  Polygon: 0.1, Avalanche: 0.4, Solana: 0.05, Gnosis: 0.2, Fantom: 0.15,
  'zkSync Era': 0.25, Linea: 0.2, Scroll: 0.25, Blast: 0.2, Mantle: 0.15,
  Mode: 0.1, Sei: 0.1, Sui: 0.05, Aptos: 0.05, Arbitrum: 0.35, BSC: 0.25,
};

export function cheapestGas(p: SnapshotProtocol): { chain: string; gas: number } {
  let best: { chain: string; gas: number } | null = null;
  for (const chain of p.chains) {
    const g = GAS_USD[chain] ?? 0.5;
    if (best === null || g < best.gas) best = { chain, gas: g };
  }
  return best ?? { chain: 'its main chain', gas: 0.5 };
}

export function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

export function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

export function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open for the full hold.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} in the narrowest fee tier that still earns.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and put the bridged funds to work in its app the same day.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt token in the same wallet.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedged position, then leave it alone.`;
  if (c.includes('prediction')) return `Fund $${capital} on ${name} and place one market position with a clear exit price written down first.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the vault shares in the farming wallet.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain} and hold it through the full hold.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield-bearing asset on ${chain} and hold it in the farming wallet.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy active for the full hold.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open for the full hold.`;
}

export interface FarmPlan {
  steps: string[];
  capital: number;
  totalCost: number;
  claim: number;
  net: number;
  hours: number;
  hourly: number;
  verdict: 'Worth' | 'Marginal' | 'Skip';
  chain: string;
  gas: number;
}

function stepText(text: string, cost: string, time: string): string {
  let s = `${text} Cost: ${cost}. Time: ${time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

export function farmPlan(p: SnapshotProtocol, age: number | null, implied: number): FarmPlan {
  const { chain, gas } = cheapestGas(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const swapFee = SWAP_RATE * capital;
  const gasTx = 4 * gas;
  const totalCost = round2(BRIDGE_USD + swapFee + gasTx);
  const claim = implied * CLAIM_RATE;
  const net = round2(claim - totalCost);
  const hours = round2(0.75 + (hold / 7) * 0.25 + 0.25);
  const hourly = round2(net / hours);
  const verdict: FarmPlan['verdict'] = net <= 0 ? 'Skip' : hourly >= 3 ? 'Worth' : 'Marginal';
  const steps = [
    stepText(`Use a fresh wallet that holds only the funds you plan to farm with ${p.name}, and keep its seed phrase offline`, `about $${gas.toFixed(2)} of gas for the first transaction`, '5 minutes'),
    stepText(`Bridge $${capital} of USDC to ${chain} for ${p.name}`, `$${BRIDGE_USD.toFixed(2)} bridge fee`, 'about 10 minutes'),
    stepText(actionFor(p, capital, chain), `$${capital} of capital plus $${swapFee.toFixed(2)} swap fee and about $${gas.toFixed(2)} of gas`, '15 minutes to set up'),
    stepText(`Make one qualifying action each week on ${p.name}, such as a deposit, a borrow, a swap or a vote, and keep a note of each one`, `about $${gas.toFixed(2)} of gas a week`, '10 minutes a week'),
    stepText(`Hold the position for at least ${hold} days so the activity is counted in more than one snapshot`, `the $${capital} stays in the position`, `${hold} days`),
    stepText(`Before you withdraw, open ${p.name}'s own points or rewards page and claim only from the link it publishes`, `about $${gas.toFixed(2)} of gas to claim`, '10 minutes'),
    stepText(`Write the wallet, the dates and every transaction in a farm log, then unwind the position in one exit transaction on ${chain}`, `about $${gas.toFixed(2)} of gas to exit`, '5 minutes plus the exit'),
  ];
  return { steps, capital, totalCost, claim, net, hours, hourly, verdict, chain, gas };
}

// ---------------------------------------------------------------- board + radar

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  launch_value_usd: number;
  odds: number;
  peer_rate: number;
  implied_value_usd: number;
  implied_lo_usd: number;
  implied_hi_usd: number;
  rank_lo: number;
  rank_hi: number;
  farm_verdict: 'Worth' | 'Marginal' | 'Skip';
  farm_claim_usd: number;
  farm_cost_usd: number;
  farm_net_usd: number;
  farm_per_hour_usd: number;
  farm_steps: string[];
  model: {
    log_launch: number;
    curve_pred_ln: number;
    ladder_terms: Record<string, number>;
  };
}

export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_days: number | null;
  watchlist: boolean;
  launch_value_usd: number;
  odds: number;
  peer_rate: number;
  implied_value_usd: number;
  implied_lo_usd: number;
  implied_hi_usd: number;
  rank_lo: number;
  rank_hi: number;
  farm_verdict: 'Worth' | 'Marginal' | 'Skip';
  farm_claim_usd: number;
  farm_cost_usd: number;
  farm_net_usd: number;
  farm_per_hour_usd: number;
  farm_steps: string[];
  curve_pred_ln: number;
  ladder_terms: Record<string, number>;
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

export interface SetAsideReason {
  reason: string;
  count: number;
}

export interface RadarData {
  as_of: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  below_floor_size: number;
  off_list_size: number;
  total_implied_usd: number;
  checksum: string;
  curve: {
    formula: string;
    spec: string;
    intercept: number;
    slope_log_tvl: number;
    r2: number;
    rmse_ln: number;
    n_comps: number;
    walk_rmse: number;
    walk_flat_rmse: number;
    walk_n_test: number;
    augmented_kept: boolean;
    augmented_mean_rmse: number;
    base_mean_rmse: number;
  };
  ladder: LadderResult;
  odds: OddsResult;
  range: RangeResult;
  farm_counts: { worth: number; marginal: number; skip: number; median_cost_usd: number };
  ledger: {
    total: number;
    ranked: number;
    live_token: number;
    live_with_mcap: number;
    comps: number;
    set_aside: number;
    set_aside_reasons: SetAsideReason[];
  };
  rows: RadarRow[];
  live: LiveRow[];
}

function byTvlDesc(a: SnapshotProtocol, b: SnapshotProtocol): number {
  return b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0);
}

/** The 198 board slugs: watchlist (40) + below-floor (138) + off-list (20). */
export function selectBoardSlugs(snapshot: Snapshot): { watchlist: SnapshotProtocol[]; belowFloor: SnapshotProtocol[]; offList: SnapshotProtocol[] } {
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const watchlist = snapshot.watchlist.map((s) => bySlug.get(s)).filter((p): p is SnapshotProtocol => p !== undefined);
  const wlSet = new Set(watchlist.map((p) => p.slug));
  const rankable = snapshot.protocols.filter((p) => isRankable(p) && !wlSet.has(p.slug));
  const belowFloor = rankable.filter((p) => p.tvl_usd < snapshot.floor_usd).sort(byTvlDesc).slice(0, 138);
  const belowSet = new Set(belowFloor.map((p) => p.slug));
  let offList = rankable.filter((p) => p.tvl_usd >= snapshot.floor_usd && !belowSet.has(p.slug)).sort(byTvlDesc).slice(0, 20);
  // Defensive fill (the snapshot holds 20 off-list rows; only used if it held fewer).
  if (offList.length < 20) {
    const have = new Set([...wlSet, ...belowSet, ...offList.map((p) => p.slug)]);
    const fill = rankable.filter((p) => !have.has(p.slug)).sort(byTvlDesc).slice(0, 20 - offList.length);
    offList = [...offList, ...fill];
  }
  if (belowFloor.length < 138) {
    const have = new Set([...wlSet, ...belowFloor.map((p) => p.slug), ...offList.map((p) => p.slug)]);
    const fill = rankable.filter((p) => !have.has(p.slug)).sort(byTvlDesc).slice(0, 138 - belowFloor.length);
    belowFloor.push(...fill);
  }
  return { watchlist, belowFloor, offList };
}

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const comps = buildComps(snapshot);
  const curve = fitSizeCurve(comps);
  const walk = walkForward(comps, curve);
  const ladder = fitLadder(comps, curve);
  // Full-comps category factors: the final model's prior (its definition).
  setLadderCatLogFactor(categoryLogFactors(comps));
  const { odds, predict } = fitOdds(snapshot);
  const { watchlist, belowFloor, offList } = selectBoardSlugs(snapshot);
  const wlSet = new Set(watchlist.map((p) => p.slug));
  const chosen = [...watchlist, ...belowFloor, ...offList];
  // Score every chosen protocol: launch value x odds = implied value.
  const scored = chosen.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    const curvePred = curvePredict(curve, p, snapshot.as_of);
    const { launch, logLaunch, terms } = ladderValue(p, snapshot.as_of, curvePred, ladder, comps, curve);
    const o = predict(p);
    const implied = Math.max(1, Math.round(launch * o.calibrated));
    return { p, age, curvePred, launch, logLaunch, terms, odds: o.calibrated, peerRate: o.peerRate, implied };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  const boot = bootstrapRanges(
    scored.map((s) => ({ slug: s.p.slug, logLaunch: s.logLaunch, odds: s.odds })),
    comps,
    curve,
    ladder,
    snapshot,
  );
  // The bootstrap band is on LAUNCH value; the board's implied band is the
  // launch band scaled by the same odds (the odds factor is shared, so the
  // band ratio is the launch band's ratio, not a stacked product).
  const board: BoardRow[] = scored.map((s, i) => {
    const farm = farmPlan(s.p, s.age, s.implied);
    const launchLo = boot.impLo.get(s.p.slug) ?? 1;
    const launchHi = boot.impHi.get(s.p.slug) ?? 1;
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      age_days: s.age,
      launch_value_usd: Math.max(1, Math.round(s.launch)),
      odds: s.odds,
      peer_rate: s.peerRate,
      implied_value_usd: s.implied,
      implied_lo_usd: Math.max(1, Math.round(launchLo * s.odds)),
      implied_hi_usd: Math.max(1, Math.round(launchHi * s.odds)),
      rank_lo: boot.rankLo.get(s.p.slug) ?? i + 1,
      rank_hi: boot.rankHi.get(s.p.slug) ?? i + 1,
      farm_verdict: farm.verdict,
      farm_claim_usd: round2(farm.claim),
      farm_cost_usd: farm.totalCost,
      farm_net_usd: farm.net,
      farm_per_hour_usd: farm.hourly,
      farm_steps: farm.steps,
      model: { log_launch: round4(s.logLaunch), curve_pred_ln: round4(s.curvePred), ladder_terms: s.terms },
    };
  });
  // Enforce non-increasing implied values after integer rounding (ties keep
  // slug order; the sort above already orders by the rounded integer).
  for (let i = 1; i < board.length; i++) {
    if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) {
      board[i]!.implied_value_usd = board[i - 1]!.implied_value_usd;
    }
  }
  const totalImplied = board.reduce((a, r) => a + r.implied_value_usd, 0);
  const checksum = fnv1a(board.map((r) => `${r.slug}:${r.implied_value_usd}`).join(','));
  const liveToken = snapshot.protocols.filter((p) => recordsToken(p));
  const liveWithMcap = liveToken.filter((p) => p.mcap_usd !== null).length;
  const rankedSet = new Set(board.map((r) => r.slug));
  const setAsideReasons = new Map<string, number>();
  for (const p of snapshot.protocols) {
    if (!isPreToken(p) || rankedSet.has(p.slug)) continue;
    // Split by floor as well as by rule, so the set-aside protocols are
    // reported as above-floor / below-floor reasons instead of one lump:
    // every pre-token, non-ranked protocol is counted exactly once, so the
    // counts still sum to the set-aside total.
    const reason = !passesVisibleLegs(p)
      ? p.tvl_usd >= snapshot.floor_usd
        ? 'excluded by the visible-legs rule (CEX / bridge / wrapped / staked / versioned), above the floor'
        : 'excluded by the visible-legs rule (CEX / bridge / wrapped / staked / versioned), below the floor'
      : p.tvl_usd >= snapshot.floor_usd
        ? 'above the floor, outside the top 20 off-list by TVL'
        : 'below the floor, outside the top 138 by TVL';
    setAsideReasons.set(reason, (setAsideReasons.get(reason) ?? 0) + 1);
  }
  const live = liveToken
    .filter((p) => p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, 24)
    .map((p) => ({ slug: p.slug, name: p.name, category: p.category, chains: p.chains, tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd, change_7d: p.change_7d }));
  const farmCounts = {
    worth: board.filter((r) => r.farm_verdict === 'Worth').length,
    marginal: board.filter((r) => r.farm_verdict === 'Marginal').length,
    skip: board.filter((r) => r.farm_verdict === 'Skip').length,
    median_cost_usd: round2(median(board.map((r) => r.farm_cost_usd))),
  };
  const rows: RadarRow[] = board.map((r) => ({
    rank: r.rank,
    slug: r.slug,
    name: r.name,
    category: r.category,
    chains: r.chains,
    tvl_usd: r.tvl_usd,
    change_7d: r.change_7d,
    age_days: r.age_days,
    watchlist: wlSet.has(r.slug),
    launch_value_usd: r.launch_value_usd,
    odds: r.odds,
    peer_rate: r.peer_rate,
    implied_value_usd: r.implied_value_usd,
    implied_lo_usd: r.implied_lo_usd,
    implied_hi_usd: r.implied_hi_usd,
    rank_lo: r.rank_lo,
    rank_hi: r.rank_hi,
    farm_verdict: r.farm_verdict,
    farm_claim_usd: r.farm_claim_usd,
    farm_cost_usd: r.farm_cost_usd,
    farm_net_usd: r.farm_net_usd,
    farm_per_hour_usd: r.farm_per_hour_usd,
    farm_steps: r.farm_steps,
    curve_pred_ln: r.model.curve_pred_ln,
    ladder_terms: r.model.ladder_terms,
  }));
  const radar: RadarData = {
    as_of: snapshot.as_of,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: watchlist.length,
    board_size: board.length,
    below_floor_size: belowFloor.length,
    off_list_size: offList.length,
    total_implied_usd: totalImplied,
    checksum,
    curve: {
      formula: `ln(mcap) = ${round4(curve.intercept)} + ${round4(curve.slopeLogTvl)} * ln(TVL)${curve.spec === 'augmented' ? ' + age/growth/chain terms' : ''} (Huber, ratio-guarded comps, no winsorisation)`,
      spec: curve.spec,
      intercept: round4(curve.intercept),
      slope_log_tvl: round4(curve.slopeLogTvl),
      r2: round4(curve.r2),
      rmse_ln: round4(curve.rmseLn),
      n_comps: curve.n,
      walk_rmse: round4(walk.rmse),
      walk_flat_rmse: round4(walk.flatRmse),
      walk_n_test: walk.nTest,
      augmented_kept: curve.augmentedKept,
      augmented_mean_rmse: round4(curve.augmentedMeanRmse),
      base_mean_rmse: round4(curve.baseMeanRmse),
    },
    ladder,
    odds,
    range: boot.range,
    farm_counts: farmCounts,
    ledger: {
      total: snapshot.protocols.length,
      ranked: board.length,
      live_token: liveToken.length,
      live_with_mcap: liveWithMcap,
      comps: comps.length,
      set_aside: snapshot.protocols.length - board.length - liveToken.length,
      set_aside_reasons: [...setAsideReasons.entries()].map(([reason, count]) => ({ reason, count })).sort((a, b) => b.count - a.count),
    },
    rows,
    live,
  };
  return { board, radar };
}

/** Why a board is not one the gate will take, or null. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
