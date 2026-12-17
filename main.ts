// Adaptive rotation bot for the 72h Solana hourly-bars sprint.
//
// Idea: buy-and-hold holds all seven symbols equally for the whole window, so
// beating it means (a) tilting toward the calmer, lower-beta names when there
// is no information yet, (b) rotating every 12 bars toward whatever has shown
// vol-adjusted momentum above its own EMA, (c) scaling total exposure down
// when the equal-weight index itself is trending down, and (d) cutting any
// position that falls 6% under cost or gives back 7% from its peak, instead
// of riding it to the flatten. Rebalances sell first and buy on the next bar,
// because a sell's proceeds never fund a buy in the same reply.

import { runBars, type BarsState, type BuyInput, type SellInput } from './vendor/makefun-bars.ts';

// Opening weights (bps of equity) before any history exists: defensive tilt
// toward WETH / JITOSOL / SOL, lighter in the high-beta memecoins.
const OPENING_BPS: Record<string, number> = {
  WETH: 2200, JITOSOL: 2000, SOL: 2000, WIF: 1200, RAY: 1000, POPCAT: 800, FARTCOIN: 800,
};
const REBALANCE_EVERY = 12;      // bars between rotations
const MAX_WEIGHT = 0.25;         // harness cap is 2500 bps; stay at it, never over
const STOP_LOSS = 0.94;          // sell if value < 94% of cost
const TRAIL_GIVEBACK = 0.93;     // sell if value < 93% of peak and peak was in profit
const BUY_SLIPPAGE_BPS = 300;
const SELL_SLIPPAGE_BPS = 500;   // exits matter more than price
const MIN_TRADE_FRAC = 0.015;    // ignore rebalances smaller than 1.5% of equity

const closes = new Map<string, number[]>();
const peakValue = new Map<string, number>();   // best mark-to-market / cost seen per position
const stoppedAt = new Map<string, number>();   // bar index of last stop-out, per symbol
let pendingTargets: Map<string, number> | null = null; // weights to buy into next bar
let ordersSent = 0;

function history(symbol: string): number[] {
  let h = closes.get(symbol);
  if (h === undefined) { h = []; closes.set(symbol, h); }
  return h;
}

/** Return over the last `lookback` bars, or over whatever history exists. */
function momentum(h: number[], lookback: number): number {
  if (h.length < 2) return 0;
  const back = Math.min(lookback, h.length - 1);
  return h[h.length - 1] / h[h.length - 1 - back] - 1;
}

/** Per-bar return volatility over the last `lookback` bars. */
function volatility(h: number[], lookback: number): number {
  const n = Math.min(lookback, h.length - 1);
  if (n < 2) return 0.01;
  const rets: number[] = [];
  for (let i = h.length - n; i < h.length; i++) rets.push(h[i] / h[i - 1] - 1);
  const mean = rets.reduce((a, x) => a + x, 0) / rets.length;
  const varSum = rets.reduce((a, x) => a + (x - mean) * (x - mean), 0);
  return Math.sqrt(varSum / rets.length) || 0.01;
}

/** EMA of the closes with the given span, seeded at the first close. */
function ema(h: number[], span: number): number {
  if (h.length === 0) return 0;
  let v = h[0];
  const k = 2 / (span + 1);
  for (let i = 1; i < h.length; i++) v += k * (h[i] - v);
  return v;
}

/**
 * Score one symbol: vol-adjusted 6h and 12h momentum, a bonus for trading
 * above its 12-bar EMA, and a penalty for sitting far below its recent high
 * (a falling knife that momentum alone would call cheap).
 */
function score(symbol: string): number {
  const h = history(symbol);
  if (h.length < 3) return 0;
  const vol = volatility(h, 12);
  const m6 = momentum(h, 6) / (vol * Math.sqrt(6) + 0.004);
  const m12 = momentum(h, 12) / (vol * Math.sqrt(12) + 0.004);
  const trend = h[h.length - 1] > ema(h, 12) ? 0.25 : -0.25;
  const high = Math.max(...h.slice(-24));
  const drawdown = h[h.length - 1] / high - 1; // <= 0
  return 1.1 * m6 + 0.9 * m12 + trend + 2.0 * drawdown;
}

/** Target weights for a rotation decided on bar `t` of the scored window. */
function rotationTargets(state: BarsState, t: number): Map<string, number> {
  const symbols = state.hello.symbols.map((s) => s.symbol);
  // Market regime from the equal-weight index's 12h momentum. (A breadth
  // overlay on top of this was tried and graded worse on the dev window:
  // it cut exposure into bounces. Momentum alone it is.)
  const indexMom = symbols.reduce((a, s) => a + momentum(history(s), 12), 0) / symbols.length;
  const exposure = indexMom < -0.03 ? 0.55 : indexMom > 0.02 ? 1.0 : 0.85;

  const ranked = symbols
    .map((s) => ({ s, sc: score(s) }))
    .filter(({ s, sc }) => sc > 0 && t - (stoppedAt.get(s) ?? -999) >= REBALANCE_EVERY)
    .sort((a, b) => b.sc - a.sc)
    .slice(0, 5);

  const targets = new Map<string, number>();
  if (ranked.length === 0) {
    // Nothing is working: park half the book in the calmest names rather
    // than going fully to cash and missing the bounce entirely.
    for (const s of ['WETH', 'SOL', 'JITOSOL']) {
      if (symbols.includes(s)) targets.set(s, 0.5 / 3);
    }
    return targets;
  }
  // Weight by score, cap each at the harness limit, renormalise to exposure.
  let weights = ranked.map(({ s, sc }) => ({ s, w: sc + 0.3 }));
  for (let iter = 0; iter < 8; iter++) {
    const total = weights.reduce((a, x) => a + x.w, 0);
    weights = weights.map(({ s, w }) => ({ s, w: Math.min((w / total) * exposure, MAX_WEIGHT) }));
    const placed = weights.reduce((a, x) => a + x.w, 0);
    if (placed >= exposure - 1e-9 || weights.every((x) => x.w >= MAX_WEIGHT - 1e-9)) break;
    const room = exposure - placed;
    const uncapped = weights.filter((x) => x.w < MAX_WEIGHT - 1e-9);
    for (const x of uncapped) x.w += room / uncapped.length;
  }
  for (const { s, w } of weights) targets.set(s, w);
  return targets;
}

/** Sells that bring every position down to its target weight. */
function excessSells(state: BarsState, targets: Map<string, number>): SellInput[] {
  const sells: SellInput[] = [];
  const equity = Number(state.equity);
  for (const [symbol, held] of state.positions) {
    const value = Number(state.value(symbol, held.qty));
    const target = (targets.get(symbol) ?? 0) * equity;
    const excess = value - target;
    if (excess <= 0) continue;
    if (target > 0 && excess < MIN_TRADE_FRAC * equity) continue;
    const qty = target <= 0 ? held.qty : (held.qty * BigInt(Math.round(excess))) / BigInt(Math.round(value));
    if (qty > 0n) sells.push({ side: 'sell', symbol, qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
  }
  return sells;
}

/** Buys that bring positions up to target, spending only cash already held. */
function deficitBuys(state: BarsState, targets: Map<string, number>): BuyInput[] {
  const buys: BuyInput[] = [];
  const equity = Number(state.equity);
  let cash = state.cash;
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const ranked = [...targets.entries()].sort((a, b) => b[1] - a[1]);
  for (const [symbol, weight] of ranked) {
    if (state.close(symbol) === null) continue;
    const held = state.positions.get(symbol);
    const value = held === undefined ? 0 : Number(state.value(symbol, held.qty));
    const deficit = weight * equity - value;
    if (deficit < MIN_TRADE_FRAC * equity) continue;
    let notional = BigInt(Math.round(deficit));
    if (notional > cash) notional = cash;
    if (notional < minNotional) continue;
    buys.push({ side: 'buy', symbol, notional_quote_units: notional, max_slippage_bps: BUY_SLIPPAGE_BPS });
    cash -= notional;
  }
  return buys;
}

await runBars({
  onBatch(state, batch) {
    for (const bar of batch.bars) history(bar.symbol).push(Number(bar.c));
    if (state.warmingUp) return [];
    const t = state.seq - state.warmupBars;
    const maxOrders = state.hello.caps.max_orders_per_bar;

    // Opening book on the first tradable bar.
    if (t === 0) {
      const targets = new Map<string, number>();
      for (const { symbol } of state.hello.symbols) {
        targets.set(symbol, (OPENING_BPS[symbol] ?? 1000) / 10_000);
      }
      const buys = deficitBuys(state, targets).slice(0, maxOrders);
      ordersSent += buys.length;
      return buys;
    }

    // Stop-loss / trailing-exit checks run every bar, rotation or not.
    const stops: SellInput[] = [];
    const stoppedNow = new Set<string>();
    for (const [symbol, held] of state.positions) {
      const value = Number(state.value(symbol, held.qty));
      const cost = Number(held.cost);
      if (cost <= 0) continue;
      const ratio = value / cost;
      const peak = Math.max(peakValue.get(symbol) ?? ratio, ratio);
      peakValue.set(symbol, peak);
      if (ratio < STOP_LOSS || (peak > 1.03 && ratio < peak * TRAIL_GIVEBACK)) {
        stops.push({ side: 'sell', symbol, qty: held.qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
        stoppedNow.add(symbol);
        stoppedAt.set(symbol, t);
        peakValue.delete(symbol);
      }
    }
    if (stops.length > 0) {
      ordersSent += stops.length;
      return stops.slice(0, maxOrders);
    }

    // Second leg of a rotation: yesterday's sells have settled into cash.
    if (pendingTargets !== null) {
      const targets = pendingTargets;
      pendingTargets = null;
      const buys = deficitBuys(state, targets).slice(0, maxOrders);
      ordersSent += buys.length;
      return buys;
    }

    // Rotation decision: sell the excess now, buy the deficit next bar.
    // The guardrail needs at least 8 trades; the opening book is 7 buys, so
    // if rotations somehow produced nothing by bar 48, force one anyway.
    if (t % REBALANCE_EVERY === 0 || (t === 48 && ordersSent < 8)) {
      const targets = rotationTargets(state, t);
      const sells = excessSells(state, targets);
      pendingTargets = targets;
      if (sells.length > 0) {
        ordersSent += sells.length;
        return sells.slice(0, maxOrders);
      }
      // Nothing to sell: fall through and buy the deficit immediately.
      pendingTargets = null;
      const buys = deficitBuys(state, targets).slice(0, maxOrders);
      ordersSent += buys.length;
      return buys;
    }

    return [];
  },
});
