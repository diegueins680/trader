// Run inside the API container. Credentials stay in that container; output is a
// bounded operational report. The only POST calls Binance's test-order probe.
// Order journal rows report outcome fields only (no ids, sizes or payloads).
// On the trading role it also replays each pinned combo with the server's own
// binary (read-only CLI backtest on public klines, credentials removed from its
// environment) and compares it with the positions the live bots recorded.
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, open, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

const env = process.env;
const secretValues = Object.entries(env)
  .filter(([key, value]) => /secret|token|password|key|credential|db_url|database_url/i.test(key) && value.length >= 4)
  .map(([, value]) => value)
  .sort((a, b) => b.length - a.length);
const safeText = value => {
  let text = String(value ?? "");
  for (const secret of secretValues) text = text.split(secret).join("[redacted]");
  return text.replace(/(signature|apiKey|apiSecret|authorization)\s*[=:]\s*[^\s,&]+/gi, "$1=[redacted]").slice(0, 700);
};
// fetch reports transport failures as a bare "fetch failed"; the reason is in error.cause.
const safeCause = cause => cause == null ? {} : {
  cause: { name: safeText(cause.name ?? "Error"), code: cause.code == null ? null : safeText(cause.code), message: safeText(cause.message) },
};
const safeError = error => ({ name: error?.name ?? "Error", message: safeText(error?.message), ...safeCause(error?.cause) });
const tenantKey = "binance:" + createHash("sha256").update(env.BINANCE_API_KEY.trim() + ":" + env.BINANCE_API_SECRET.trim()).digest("hex");
const headers = { authorization: "Bearer " + env.TRADER_API_TOKEN, "x-tenant-key": tenantKey };
// Always the loopback API. The port is 8080 on the servers; this script's own test sets another.
const apiBase = "http://127.0.0.1:" + (/^\d{2,5}$/.test(env.TRADER_INSPECT_API_PORT ?? "") ? env.TRADER_INSPECT_API_PORT : "8080");
const request = async (route, payload) => {
  const response = await fetch(apiBase + route, {
    headers: { ...headers, ...(payload ? { "content-type": "application/json" } : {}) },
    method: payload ? "POST" : "GET",
    ...(payload ? { body: JSON.stringify(payload) } : {}),
    signal: AbortSignal.timeout(90000),
  });
  if (!response.ok) throw Error(`HTTP ${response.status} on ${route}`);
  return response.json();
};
const result = { capturedAt: new Date().toISOString(), role: env.TRADER_SERVER_ROLE, durationsMs: {} };
const attempt = async (key, action) => {
  const startedAt = performance.now();
  try { result[key] = await action(); } catch (error) { result[key] = { error: safeError(error) }; }
  result.durationsMs[key] = Math.round(performance.now() - startedAt);
};
await attempt("health", () => request("/health"));
// `/ready` answers 503 while the live auto-start loop re-reads the venue's positions:
// every cycle revokes readiness before that scan and publishes it again when the scan
// returns, and a failed scan leaves it revoked until the next cycle. One sample can land
// in that window, so the endpoint is polled until it reports ready or two cycles have
// passed. Only that 503 answer is retried; any other failure is reported at once.
await attempt("ready", async () => {
  // The cycle length as the server reads it (TRADER_BOT_COMBOS_POLL_SEC, 30 s unless set to 5 or more).
  const cycleRaw = (env.TRADER_BOT_COMBOS_POLL_SEC ?? "").trim();
  const cycleSec = /^\d{1,6}$/.test(cycleRaw) && Number(cycleRaw) >= 5 ? Number(cycleRaw) : 30;
  // Two cycles plus slack, at most 150 s. This script's own test sets a shorter wait.
  const waitMs = /^\d{1,6}$/.test(env.TRADER_INSPECT_READY_WAIT_MS ?? "") ? Number(env.TRADER_INSPECT_READY_WAIT_MS) : Math.min(150, 2 * cycleSec + 10) * 1000;
  const startedAt = performance.now();
  const notReady = new Map();
  for (let samples = 1, delayMs = 250; ; samples += 1, delayMs = Math.min(2000, delayMs * 2)) {
    const response = await fetch(apiBase + "/ready", { headers, signal: AbortSignal.timeout(30000) });
    if (!response.ok && response.status !== 503) throw Error(`HTTP ${response.status} on /ready`);
    const body = await response.json();
    const status = typeof body?.status === "string" && /^[a-z][a-z_]{0,39}$/.test(body.status) ? body.status : "unknown";
    const ready = response.ok && body?.ready === true;
    if (!ready) notReady.set(status, (notReady.get(status) ?? 0) + 1);
    // Stop at the first ready answer, or when the next sample would start after the wait.
    if (ready || performance.now() - startedAt + delayMs > waitMs) {
      const flag = value => typeof value === "boolean" ? value : null;
      return { status, ready, draining: flag(body?.draining), botRecoveryReady: flag(body?.botRecoveryReady), samples, waitMs, notReady: Object.fromEntries(notReady) };
    }
    await new Promise(resolve => setTimeout(resolve, delayMs));
  }
});
result.configuration = Object.fromEntries([
  "TRADER_SERVER_ROLE", "TRADER_BOT_TRADE", "TRADER_BINANCE_LIVE", "TRADER_BOT_AUTOSTART",
  "TRADER_OPTIMIZER_ENABLED", "TRADER_OPTIMIZER_EVERY_SEC", "TRADER_OPTIMIZER_TIMEOUT_SEC",
  "TRADER_BOT_NEURAL_GOVERNOR_ENABLED", "TRADER_BOT_NEURAL_GOVERNOR_ROLLOUT_MODE",
  "TRADER_OPTIMIZER_TRIALS", "TRADER_OPTIMIZER_OBJECTIVE", "TRADER_OPTIMIZER_TRIAL_HEAP_CAP",
  "TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN", "TRADER_OPTIMIZER_MAX_WF_SHARPE_STD", "TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT",
  "TRADER_OPTIMIZER_HYPERBAND", "TRADER_OPTIMIZER_HYPERBAND_SEED_BUDGET", "TRADER_BOT_COMBOS_POLL_SEC",
  "TRADER_TOP_COMBOS_BACKTEST_ENABLED", "TRADER_TOP_COMBOS_SYNC_EVERY_SEC",
  "TRADER_BOT_START_ADOPTION_MAX_POSITION_SIZE_CAP", "TRADER_BOT_MAX_GROSS_EXPOSURE", "TRADER_BOT_SYMBOLS", "TRADER_PORTFOLIO_AUTO_GRADUATE_STARTED_AT_MS",
  "TRADER_PORTFOLIO_SELECTOR_ROLLOUT_MODE", "TRADER_PORTFOLIO_AUTO_GRADUATE_MIN_DAILY_OBSERVATIONS",
].map(key => [key, env[key] ?? null]));
await attempt("fleet", async () => {
  const status = await request("/bot/status?tail=1");
  const bots = status.multi ? status.bots : [status];
  return {
    selector: status.portfolioSelector,
    bots: bots.map(bot => ({
      symbol: bot.symbol, running: bot.running, live: bot.live, interval: bot.interval,
      tradeEnabled: bot.settings?.tradeEnabled, protectionOrders: bot.settings?.protectionOrders,
      learning: bot.neuralGovernor ? {
        enabled: bot.neuralGovernor.enabled,
        rolloutMode: bot.neuralGovernor.rolloutMode,
        tradingIntervalCandles: bot.neuralGovernor.state?.candleCount ?? null,
        shadowCandles: Object.fromEntries(Object.entries(bot.intervalLearning ?? {})
          .map(([interval, study]) => [interval, study.studyState?.candleCount ?? 0])),
      } : null,
      halted: bot.halted, error: bot.error ? safeText(bot.error) : null,
      updatedAtMs: bot.updatedAtMs, polledAtMs: bot.polledAtMs, position: bot.positions?.at(-1),
      activeUuid: bot.performance?.closeTiming?.comboUuid,
      consecutiveOrderErrors: bot.consecutiveOrderErrors, dayTrades: bot.dayTrades,
      action: bot.latestSignal?.action, reason: bot.decisionTrace?.reason,
      outcome: bot.decisionTrace?.outcome,
      startedAtMs: bot.startedAtMs, hasOpenTrade: bot.openTrade != null,
      lastOrder: bot.lastOrder ? { sent: bot.lastOrder.sent, side: bot.lastOrder.side, status: bot.lastOrder.status, filled: (bot.lastOrder.executedQty ?? 0) > 0, message: safeText(bot.lastOrder.message) } : null,
      stages: (bot.decisionTrace?.stages ?? []).slice(0, 24).map(stage => `${safeText(stage.label).slice(0, 60)}=${safeText(stage.status).slice(0, 30)}`),
    })),
  };
});
if (env.TRADER_SERVER_ROLE === "trading") await attempt("binanceTest", async () => {
  const probe = await request("/binance/keys", { platform: "binance", market: "futures", binanceSymbol: "BNBUSDT", orderQuote: 10 });
  return { market: probe.market, testnet: probe.testnet, signed: probe.signed, tradeTest: probe.tradeTest };
});
// `/optimizer/combos` answers from the body the server built last. When the board's inputs
// have changed since, it marks that body `X-Top-Combos-Stale: 1` and starts one rebuild in the
// background, so after a quiet spell the first answer can be days old. The endpoint is asked
// again until it serves a body that is not marked stale, or one built after this inspection
// first asked: the board's inputs change every few minutes, so a body can be marked again as
// soon as it is built. Only the marked answer is asked again; any other failure is reported
// at once.
const currentBoard = async () => {
  // A rebuild waits for a replica sync pass to release the build gate and then takes under a
  // minute: about five minutes in all at worst. This script's own test sets a shorter wait.
  const waitMs = /^\d{1,7}$/.test(env.TRADER_INSPECT_BOARD_WAIT_MS ?? "") ? Number(env.TRADER_INSPECT_BOARD_WAIT_MS) : 360000;
  const askedAtMs = Date.now();
  const startedAt = performance.now();
  let board = null, etag = null;
  for (let requests = 1, delayMs = 1000; ; requests += 1, delayMs = Math.min(5000, delayMs * 2)) {
    // The tag of the body already held is the validator, so the server answers 304 instead
    // of sending that body again while it is still the one it holds.
    const response = await fetch(apiBase + "/optimizer/combos", { headers: { ...headers, ...(etag ? { "if-none-match": etag } : {}) }, signal: AbortSignal.timeout(90000) });
    if (response.status !== 304 || board == null) {
      if (!response.ok) throw Error(`HTTP ${response.status} on /optimizer/combos`);
      board = await response.json();
      etag = response.headers.get("etag");
    }
    const builtAtMs = typeof board?.generatedAtMs === "number" && Number.isFinite(board.generatedAtMs) ? board.generatedAtMs : null;
    const stale = response.headers.get("x-top-combos-stale") === "1" && !(builtAtMs != null && builtAtMs >= askedAtMs);
    const waitedMs = Math.round(performance.now() - startedAt);
    // Stop at the first current body, or when the next request would start after the wait.
    if (!stale || waitedMs + delayMs > waitMs) return { board, freshness: { stale, ageMs: builtAtMs == null ? null : Date.now() - builtAtMs, requests, waitedMs, waitMs } };
    await new Promise(resolve => setTimeout(resolve, delayMs));
  }
};
let boardCombos = [];
await attempt("leaderboard", async () => {
  const { board, freshness } = await currentBoard();
  const combos = board.combos ?? [];
  boardCombos = combos;
  const symbols = (env.TRADER_BOT_SYMBOLS ?? "").split(",");
  const pins = (env.TRADER_TOP_COMBO_DEPLOYABLE_OVERRIDE_UUIDS ?? "").split(",");
  const missing = ["AAVEUSDT", "ATOMUSDT", "DOGEUSDT", "ETHUSDT", "FILUSDT", "LINKUSDT", "SOLUSDT"];
  const row = combo => ({
    uuid: combo.uuid, symbol: combo.params?.binanceSymbol ?? combo.params?.symbol,
    createdAtMs: combo.createdAtMs, finalEquity: combo.finalEquity, objective: combo.objective,
    processing: combo.processing, method: combo.params?.method, interval: combo.params?.interval,
    bars: combo.params?.bars, lookbackWindow: combo.params?.lookbackWindow,
    hiddenSize: combo.params?.hiddenSize, epochs: combo.params?.epochs,
  });
  const tiers = {};
  for (const combo of combos) { const tier = combo.processing?.tier ?? "unknown"; tiers[tier] = (tiers[tier] ?? 0) + 1; }
  return {
    count: combos.length, tiers, generatedAtMs: board.generatedAtMs, freshness,
    newest: combos.slice().sort((a, b) => b.createdAtMs - a.createdAtMs).slice(0, 4).map(row),
    pins: pins.filter(Boolean).map((uuid, i) => { const combo = combos.find(x => x.uuid === uuid); return { symbol: combo?.params?.binanceSymbol ?? combo?.params?.symbol ?? (env.TRADER_SERVER_ROLE === "trading" ? symbols[i] : null), uuid, present: !!combo, processing: combo?.processing, backtest: combo ? { interval: combo.params?.interval, bars: combo.params?.bars, openThreshold: combo.openThreshold ?? combo.params?.openThreshold, tradeCount: combo.metrics?.tradeCount, roundTrips: combo.metrics?.roundTrips, positionChanges: combo.metrics?.positionChanges, exposure: combo.metrics?.exposure, avgHoldingPeriods: combo.metrics?.avgHoldingPeriods, orderQuoteFraction: combo.params?.orderQuoteFraction ?? null, maxPositionSize: combo.params?.maxPositionSize ?? null, minPositionSize: combo.params?.minPositionSize ?? null, confidenceSizing: combo.params?.confidenceSizing ?? null } : null }; }),
    // Backtest activity for the best strict deployable candidates of every symbol,
    // so pin reviews can compare expected trade frequency, not only score.
    candidates: Object.entries(combos.reduce((bySymbol, combo) => {
      const symbol = combo.params?.binanceSymbol ?? combo.params?.symbol;
      if (symbol && combo.processing?.tier === "deployable" && !combo.processing?.relaxed) (bySymbol[symbol] ??= []).push(combo);
      return bySymbol;
    }, {})).sort(([a], [b]) => a.localeCompare(b)).map(([symbol, list]) => ({
      symbol, strictCount: list.length,
      top: list.sort((a, b) => (b.processing?.validatedScore ?? 0) - (a.processing?.validatedScore ?? 0)).slice(0, 3).map(combo => ({
        uuid: combo.uuid, createdAtMs: combo.createdAtMs, method: combo.params?.method, interval: combo.params?.interval,
        bars: combo.params?.bars, validatedScore: combo.processing?.validatedScore, bucket: combo.processing?.mapEliteBucket,
        finalEquity: combo.finalEquity, openThreshold: combo.openThreshold ?? combo.params?.openThreshold,
        tradeCount: combo.metrics?.tradeCount, roundTrips: combo.metrics?.roundTrips, exposure: combo.metrics?.exposure,
        avgHoldingPeriods: combo.metrics?.avgHoldingPeriods, maxDrawdown: combo.metrics?.maxDrawdown,
        maxPositionSize: combo.params?.maxPositionSize ?? null, minPositionSize: combo.params?.minPositionSize ?? null,
      })),
    })),
    replacements: missing.map(symbol => ({ symbol, strict: combos.filter(combo => (combo.params?.binanceSymbol ?? combo.params?.symbol) === symbol && combo.processing?.tier === "deployable" && !combo.processing?.relaxed).slice(0, 5).map(row) })),
  };
});
// Replay: run every pinned combo through the live adoption path over the last 30
// days and compare, bar by bar, with the position the live bot recorded ("bot.bar"
// operations). Output is limited to counts, directions and bar times.
if (env.TRADER_SERVER_ROLE === "trading") await attempt("replay", async () => {
  const windowMs = 30 * 86400000;
  const fromMs = Date.now() - windowMs;
  const pins = (env.TRADER_TOP_COMBO_DEPLOYABLE_OVERRIDE_UUIDS ?? "").split(",").filter(Boolean);
  const intervalMs = text => {
    const match = /^(\d+)([mhdw])$/.exec(text ?? "");
    return match ? Number(match[1]) * { m: 60000, h: 3600000, d: 86400000, w: 604800000 }[match[2]] : null;
  };
  // The child gets no credentials, database, state, journal or bucket settings, and runs in a scratch directory.
  const childEnv = Object.fromEntries(Object.entries(env).filter(([key]) => !/secret|token|password|key|credential|db_url|database|journal|state|s3_|aws|ops_|webhook|trade_log/i.test(key)));
  const adoptionFlags = [
    ...(env.TRADER_BOT_START_ADOPTION_MAX_POSITION_SIZE_CAP ? ["--adoption-max-position-size-cap", env.TRADER_BOT_START_ADOPTION_MAX_POSITION_SIZE_CAP] : []),
    ...(/^(true|1)$/i.test(env.TRADER_BOT_START_ADOPTION_RELAX_GATES ?? "") ? ["--adoption-relax-gates"] : []),
    ...(env.TRADER_BOT_START_ADOPTION_RELAX_TARGET_COUNT ? ["--adoption-relax-target-count", env.TRADER_BOT_START_ADOPTION_RELAX_TARGET_COUNT] : []),
  ];
  const run = (args, cwd) => new Promise((resolve, reject) => execFile("trader-hs", args, { cwd, env: childEnv, timeout: 150000, maxBuffer: 64 * 1024 * 1024 }, (error, stdout, stderr) => error ? reject(Error(`replay exited ${error.code ?? error.signal}: ${safeText(String(stderr).trim().split("\n").slice(-4).join(" | "))}`)) : resolve(stdout)));
  // One request returns at most 5000 operations (the newest), so the window is read in
  // time slices that each hold fewer; a full slice means records were dropped.
  const opsInWindow = async (kind, symbol, sliceMs) => {
    const all = [];
    const until = Date.now();
    for (let from = fromMs; from < until; from += sliceMs) {
      const page = (await request(`/ops?kind=${kind}&symbol=${encodeURIComponent(symbol)}&fromMs=${from}&toMs=${Math.min(until, from + sliceMs) - 1}&limit=5000`)).ops ?? [];
      if (page.length >= 5000) throw Error(`more than 5000 ${kind} operations in one slice`);
      all.push(...page);
    }
    return all;
  };
  const direction = value => Math.sign(Number(value) || 0);
  const iso = ms => new Date(ms).toISOString().slice(0, 16) + "Z";
  // Bars where a series goes from flat to a position, or flips side.
  const entries = series => series.filter(([, dir], i) => dir !== 0 && (i === 0 ? false : series[i - 1][1] !== dir)).map(([openTime, dir]) => ({ openTime: iso(openTime), direction: dir === 2 ? null : dir }));
  const scratch = await mkdtemp(path.join(tmpdir(), "audit-replay-"));
  const rows = [];
  try {
    for (const uuid of pins) {
      const combo = boardCombos.find(candidate => candidate.uuid === uuid);
      const symbol = combo?.params?.binanceSymbol ?? combo?.params?.symbol ?? null;
      const row = { symbol, uuid, method: combo?.params?.method ?? null, interval: combo?.params?.interval ?? null };
      rows.push(row);
      const startedAt = performance.now();
      try {
        if (!combo || !symbol) throw Error("pinned combo is not on the leaderboard");
        const step = intervalMs(combo.params.interval);
        const bars = Number(combo.params.bars);
        if (!step || !(bars > 0)) throw Error("combo has no usable interval or bars");
        const file = path.join(scratch, uuid + ".json");
        await writeFile(file, JSON.stringify({ combos: [combo] }));
        const wanted = Math.ceil(windowMs / step) + 2;
        // The CLI reads at most 1000 bars from the exchange, so the closed klines are
        // fetched here (public endpoint, no credentials) and passed as a file.
        const spot = combo.params.market === "spot";
        const klines = [];
        for (let endTime = null; klines.length < bars + 1;) {
          const url = `${spot ? "https://api.binance.com/api/v3" : "https://fapi.binance.com/fapi/v1"}/klines?symbol=${encodeURIComponent(symbol)}&interval=${combo.params.interval}&limit=1000${endTime == null ? "" : "&endTime=" + endTime}`;
          const response = await fetch(url, { signal: AbortSignal.timeout(30000) });
          if (!response.ok) throw Error(`HTTP ${response.status} fetching klines`);
          const page = await response.json();
          if (!Array.isArray(page) || page.length === 0) break;
          klines.unshift(...page);
          endTime = page[0][0] - 1;
          if (page.length < 1000) break;
        }
        const now = Date.now();
        const closed = klines.filter(kline => kline[6] < now).slice(-bars);
        if (closed.length < Math.min(bars, wanted + 200)) throw Error(`only ${closed.length} closed klines available`);
        const data = path.join(scratch, uuid + ".csv");
        await writeFile(data, "openTimeMs,open,high,low,close,volume,closeTimeMs\n" + closed.map(kline => kline.slice(0, 7).join(",")).join("\n") + "\n");
        const header = "openTimeMs,open,high,low,close,volume,closeTimeMs\n";
        const replayOn = async (dataFile, barCount, comboFile = file) => JSON.parse(await run([
          "+RTS", "-N2", "-M2g", "-RTS", "--data", dataFile, "--price-column", "close", "--high-column", "high", "--low-column", "low",
          ...(spot ? [] : ["--futures"]), "--interval", combo.params.interval, "--bars", String(barCount),
          "--backtest-ratio", String(Math.min(0.9, wanted / barCount)),
          "--adopt-combo-file", comboFile, "--adopt-combo-uuid", uuid, ...adoptionFlags,
          // Live bots take this setting from the environment; the CLI needs the flag and the symbol to map.
          ...(/^(true|1|yes|on)$/i.test(env.TRADER_CROSS_EXCHANGE_COINBASE ?? "") ? ["--cross-exchange-coinbase", "--cross-exchange-symbol", symbol] : []),
          "--json",
        ], scratch));
        const backtest = (await replayOn(data, closed.length)).backtest;
        // Decision state per bar: a trade is held from the bar whose close opened it
        // (entryIndex) up to the bar before its exit. positions[i] is the position left
        // after the following bar, so an intrabar stop or target there would hide the
        // decision; it supplies the side and any position not closed by a trade. A trade
        // stopped out in its first bar has no recorded side (UNKNOWN_SIDE).
        const UNKNOWN_SIDE = 2;
        const state = backtest.positions.map(direction);
        for (const trade of backtest.trades ?? []) {
          const first = trade.entryIndex, last = Math.max(first, trade.exitIndex - 1);
          if (!(first >= 0 && last < state.length)) continue;
          const side = state.slice(first, last + 1).find(dir => dir !== 0) ?? UNKNOWN_SIDE;
          for (let i = first; i <= last; i += 1) if (state[i] === 0) state[i] = side;
        }
        const covered = backtest.openTimes[0];
        if (!(covered <= fromMs + 2 * step)) throw Error(`replay covers only ${((Date.now() - covered) / 86400000).toFixed(1)} of 30 days`);
        const replay = state.map((dir, i) => [backtest.openTimes[i], dir]).filter(([openTime]) => openTime >= fromMs);
        const same = (replayDir, liveDir) => replayDir === liveDir || (replayDir === UNKNOWN_SIDE && liveDir !== 0);
        const ops = await opsInWindow("bot.bar", symbol, Math.max(step * 2000, 86400000));
        const liveByBar = new Map();
        const liveReasonByBar = new Map();
        let otherCombo = 0;
        for (const op of ops.slice().sort((a, b) => a.atMs - b.atMs)) {
          const bar = op.result ?? {};
          if (typeof bar.openTime !== "number") continue;
          if (op.comboUuid !== uuid || bar.interval !== combo.params.interval) { otherCombo += 1; continue; }
          liveByBar.set(bar.openTime, direction(bar.position));
          // Present on bars recorded by builds that store the decision with the bar.
          if (bar.reason != null || bar.action != null) liveReasonByBar.set(bar.openTime, { action: safeText(bar.action ?? "").slice(0, 60) || null, outcome: safeText(bar.outcome ?? "").slice(0, 30) || null, reason: bar.reason == null ? null : safeText(bar.reason).slice(0, 80) });
        }
        const live = [...liveByBar.entries()].sort((a, b) => a[0] - b[0]);
        const compared = replay.filter(([openTime]) => liveByBar.has(openTime));
        const differing = compared.filter(([openTime, dir]) => !same(dir, liveByBar.get(openTime)));
        const orders = (await opsInWindow("bot.order", symbol, 5 * 86400000)).filter(op => op.comboUuid === uuid && op.result?.interval === combo.params.interval);
        // What the live bot reported right after each differing bar closed (halt, error),
        // and the outcome of its order attempts: outcome fields only.
        const differingBars = [];
        for (const [openTime, dir] of differing.slice(-12)) {
          const after = ((await request(`/ops?kind=bot.status&symbol=${encodeURIComponent(symbol)}&fromMs=${openTime + step}&toMs=${openTime + 2 * step}&limit=5000`)).ops ?? []).sort((a, b) => a.atMs - b.atMs)[0]?.result;
          differingBars.push({ openTime: iso(openTime), replay: dir === UNKNOWN_SIDE ? null : dir, live: liveByBar.get(openTime), liveDecision: liveReasonByBar.get(openTime) ?? null, liveStatus: after ? { running: after.running, halted: after.halted, haltReason: after.haltReason == null ? null : safeText(after.haltReason).slice(0, 120), error: after.error == null ? null : safeText(after.error).slice(0, 160) } : null });
        }
        // For the newest differing bars that carry the live decision, the latest-signal
        // decision (the function the live bot calls) on the same history ending at that
        // bar. It separates a backtest/signal disagreement from a live-only input or gate.
        const replayEntryTimes = new Set(entries(replay).map(entry => entry.openTime));
        const entryDiffering = differing.filter(([openTime]) => replayEntryTimes.has(iso(openTime))).slice(-5).map(([openTime, dir]) => differingBars.find(bar => bar.openTime === iso(openTime)) ?? (differingBars.push({ openTime: iso(openTime), replay: dir === UNKNOWN_SIDE ? null : dir, live: liveByBar.get(openTime), liveDecision: liveReasonByBar.get(openTime) ?? null, liveStatus: null }), differingBars[differingBars.length - 1]));
        const withDecision = entryDiffering;
        for (const bar of withDecision) {
          const upTo = closed.filter(kline => iso(kline[0]) <= bar.openTime);
          try {
            if (upTo.length < 200 || iso(upTo[upTo.length - 1][0]) !== bar.openTime) throw Error("bar is not in the fetched history");
            const cut = path.join(scratch, uuid + ".cut.csv");
            await writeFile(cut, header + upTo.map(kline => kline.slice(0, 7).join(",")).join("\n") + "\n");
            const number = value => typeof value === "number" && Number.isFinite(value) ? Number(value.toPrecision(4)) : null;
            const decision = signal => ({ action: safeText(signal.action ?? "").slice(0, 60) || null, chosenDir: signal.chosenDir ?? null, positionSize: number(signal.positionSize), volatility: number(signal.volatility), confidence: number(signal.confidence) });
            bar.signalAtBar = decision((await replayOn(cut, upTo.length)).backtest?.latestSignal ?? {});
            // A size-floor hold: the same decision with the combo's size floor removed
            // shows whether the floor alone vetoed the entry, and the size it vetoed.
            if (/MIN_SIZE/.test(bar.signalAtBar.action ?? "")) {
              const whatIf = async overrides => {
                const variant = path.join(scratch, uuid + ".variant.json");
                await writeFile(variant, JSON.stringify({ combos: [{ ...combo, params: { ...combo.params, minPositionSize: 0, ...overrides } }] }));
                return decision((await replayOn(cut, upTo.length, variant)).backtest?.latestSignal ?? {});
              };
              bar.signalAtBarWithoutSizeFloor = await whatIf({});
              bar.alsoWithoutFundingOi = await whatIf({ fundingOiAware: false });
              bar.alsoWithoutRegimeSizing = await whatIf({ regimeTrendSizeMult: 1, regimeMrSizeMult: 1, regimeHighVolSizeMult: 1 });
              const index = backtest.openTimes.findIndex(openTime => iso(openTime) === bar.openTime);
              // The position left after the following bar: null when the trade was closed inside
              // that bar, and lower than the entry size after a partial exit.
              bar.replaySizeAfterBar = index >= 0 && Math.abs(backtest.positions[index]) > 0 ? number(Math.abs(backtest.positions[index])) : null;
            }
          } catch (error) { bar.signalAtBar = { error: safeError(error) }; }
        }
        const liveOrders = orders.slice().sort((a, b) => a.atMs - b.atMs).slice(-12).map(op => {
          const order = op.result?.event?.order ?? {};
          const risk = order.marketRisk;
          return { at: iso(op.atMs), opSide: op.result?.event?.opSide ?? null, sent: order.sent, side: order.side, status: order.status, reduceOnly: order.reduceOnly, filled: (order.executedQty ?? 0) > 0, message: safeText(order.message).slice(0, 200), marketRisk: risk ? { allowed: risk.allowed, reasons: (risk.reasons ?? []).slice(0, 6).map(safeText) } : null };
        });
        Object.assign(row, {
          historyBars: closed.length, replayFrom: iso(covered),
          replayBars: replay.length, replayBarsInPosition: replay.filter(([, dir]) => dir !== 0).length, replayEntryCount: entries(replay).length, replayEntries: entries(replay).slice(-12),
          liveBars: live.length, liveBarsOnOtherComboOrInterval: otherCombo, liveBarsInPosition: live.filter(([, dir]) => dir !== 0).length, liveEntryCount: entries(live).length, liveEntries: entries(live).slice(-12),
          liveOrderEvents: orders.length,
          comparedBars: compared.length, agreeingBars: compared.length - differing.length,
          differingBarCount: differing.length, differingBars, liveOrders,
          replayLatestAction: safeText(backtest.latestSignal?.action ?? "").slice(0, 60) || null,
        });
      } catch (error) { row.error = safeError(error); }
      row.durationMs = Math.round(performance.now() - startedAt);
    }
  } finally { await rm(scratch, { recursive: true, force: true }); }
  const sum = key => rows.reduce((total, row) => total + (row[key] ?? 0), 0);
  return {
    windowDays: 30, fromMs,
    totals: { pins: rows.length, failed: rows.filter(row => row.error).length, replayBars: sum("replayBars"), comparedBars: sum("comparedBars"), agreeingBars: sum("agreeingBars"), replayEntries: sum("replayEntryCount"), liveEntries: sum("liveEntryCount"), liveOrderEvents: sum("liveOrderEvents") },
    pins: rows,
  };
});
// The journal's files, newest first, and the events in the last 8 MiB of one of them.
const journalFiles = async () => {
  const files = [];
  const walk = async (directory, depth = 0) => {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const name = path.join(directory, entry.name);
      if (entry.isDirectory() && depth < 2) await walk(name, depth + 1);
      else if (entry.isFile()) { const info = await stat(name); files.push({ name, mtime: info.mtimeMs, size: info.size }); }
    }
  };
  await walk(env.TRADER_JOURNAL_DIR);
  return files.sort((a, b) => b.mtime - a.mtime);
};
const journalTailBytes = 8 * 1024 * 1024;
async function* journalEvents(file) {
  const handle = await open(file.name);
  try {
    const length = Math.min(file.size, journalTailBytes);
    const buffer = Buffer.alloc(length);
    await handle.read(buffer, 0, length, file.size - length);
    const lines = buffer.toString("utf8").split("\n");
    if (file.size > length) lines.shift();
    for (const line of lines) {
      let event; try { event = JSON.parse(line); } catch { continue; }
      if (event != null) yield event;
    }
  } finally { await handle.close(); }
}
await attempt("journal", async () => {
  const files = await journalFiles();
  const rows = [];
  const counts = {};
  for (const file of files.slice(0, 3)) {
    for await (const event of journalEvents(file)) {
      const type = event.type ?? event.kind ?? "unknown";
      counts[type] = (counts[type] ?? 0) + 1;
      if (type === "bot.order") {
        // Outcome fields only: no order ids, quantities or raw exchange payloads.
        const order = event.event?.order ?? {};
        const risk = order.marketRisk;
        const outcome = item => ({ sent: item.sent, mode: item.mode, side: item.side, status: item.status, reduceOnly: item.reduceOnly, filled: (item.executedQty ?? 0) > 0, message: safeText(item.message) });
        rows.push({
          type, atMs: event.atMs, symbol: event.symbol, market: event.market, partial: event.partial === true,
          opSide: event.event?.opSide, ...outcome(order),
          precedingClose: order.precedingClose ? outcome(order.precedingClose) : null,
          marketRisk: risk ? { allowed: risk.allowed, admissionOutcome: risk.admissionOutcome, reasons: (risk.reasons ?? []).slice(0, 8).map(safeText), edgeBps: risk.edgeBps, spreadBps: risk.spreadBps, impactBps: risk.impactBps, markBasisBps: risk.markBasisBps } : null,
        });
        continue;
      }
      if (!/optimizer|graduat|sync.*(fail|error)|autostart.*(fail|error)/i.test(type)) continue;
      const selected = Object.fromEntries(Object.entries(event).filter(([key, value]) => /^(type|atMs|symbol|count|admittedCount|newestCreatedAtMs|boardCount|beforeCount|afterCount|trials|durationMs|elapsedMs|exitCode|reason|summary|error|message|phase|status|objective)$/.test(key) && ["string", "number", "boolean"].includes(typeof value)).map(([key, value]) => [key, typeof value === "string" ? safeText(value) : value]));
      rows.push(selected);
    }
  }
  rows.sort((a, b) => (a.atMs ?? 0) - (b.atMs ?? 0));
  return { files: files.slice(0, 3).map(file => ({ name: path.basename(file.name), mtime: new Date(file.mtime).toISOString(), size: file.size })), counts, recent: rows.slice(-35) };
});
// How selective the optimizer's admission gates are, in counts and ratios only.
// `runs` sums the per-run record summaries the auto-optimizer journals for each
// attempt, whatever its outcome (merged, process failed, merge failed): a trial is
// counted once, under the first gate it failed, and a walk-forward Sharpe-mean
// rejection already includes the multiple-testing haircut. `byAttempt` covers the
// newest three journal files and `byProcess` gives the same sums for each of the
// newest twelve server processes. `trialCounts` are the per-scope trial counts that
// size that haircut, and `recentAdmissions` shows how far above the floor the
// admitted combos sit.
await attempt("optimizerSelection", async () => {
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const rounded = value => Number(value.toPrecision(4));
  // Nearest-rank quantiles of a non-empty list.
  const quantiles = (values, shown = rounded) => {
    if (values.length === 0) return null;
    const sorted = values.slice().sort((a, b) => a - b);
    const at = fraction => shown(sorted[Math.round(fraction * (sorted.length - 1))]);
    return { min: at(0), p10: at(0.1), median: at(0.5), max: at(1) };
  };
  const setting = key => { const raw = (env[key] ?? "").trim(); const value = Number(raw); return raw !== "" && Number.isFinite(value) ? value : null; };
  const gate = {
    minWfSharpeMean: setting("TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN"), maxWfSharpeStd: setting("TRADER_OPTIMIZER_MAX_WF_SHARPE_STD"),
    trialsHaircut: setting("TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT"),
  };
  const summaryKeys = ["records", "eligible", "activityFiltered", "exposureFiltered", "openThresholdFiltered", "minEdgeFiltered", "sharpeFiltered", "calmarFiltered", "walkForwardMissing", "walkForwardSharpeMeanFiltered", "walkForwardSharpeStdFiltered", "recoveryFiltered", "timeouts"];
  const count = value => finite(value) && value > 0 ? value : 0;
  const tally = () => ({ attempts: new Map(), fromMs: null, toMs: null });
  const bucket = (attempts, name) => {
    const label = typeof name === "string" && /^[a-z][a-z0-9-]{0,39}$/.test(name) ? name : "unknown";
    const key = attempts.has(label) || attempts.size < 6 ? label : "other";
    if (!attempts.has(key)) attempts.set(key, { runs: 0, runsWithAdmission: 0, runsWithEligible: 0, runsWithNewerCombo: 0, failedRuns: 0, mergeFailedRuns: 0, admitted: 0, ...Object.fromEntries(summaryKeys.map(name => [name, 0])) });
    return attempts.get(key);
  };
  const add = (into, event) => {
    const type = event.type;
    const processFailed = type === "optimizer.auto.run_failed", mergeFailed = type === "optimizer.auto.merge_failed";
    if (!processFailed && !mergeFailed && type !== "optimizer.auto.admitted" && type !== "optimizer.auto.no_admission") return;
    if (finite(event.atMs)) { into.fromMs = Math.min(into.fromMs ?? event.atMs, event.atMs); into.toMs = Math.max(into.toMs ?? event.atMs, event.atMs); }
    // A failed outcome carries its attempt and record summary at the top level, a merged one under `details`.
    const outcome = processFailed || mergeFailed ? event : event.details ?? {};
    const slot = bucket(into.attempts, outcome.attempt);
    if (processFailed) slot.failedRuns += 1;
    else if (mergeFailed) slot.mergeFailedRuns += 1;
    else {
      slot.runs += 1;
      // "Admitted" is the journal's own count: board UUIDs present after the merge and absent
      // before it. The merge has other inputs than the run's trials, so it can be positive
      // when no trial was eligible. The two counters after it are the ones that need a new trial.
      if (type === "optimizer.auto.admitted") slot.runsWithAdmission += 1;
      slot.admitted += count(outcome.admission?.admittedCount);
      if (count(outcome.recordsSummary?.eligible) > 0) slot.runsWithEligible += 1;
      const newestBefore = outcome.admission?.newestBeforeMs, newestAfter = outcome.admission?.newestAfterMs;
      if (finite(newestAfter) && (!finite(newestBefore) || newestAfter > newestBefore)) slot.runsWithNewerCombo += 1;
    }
    // Trials of a failed attempt were scored against the same gates, so they count too.
    for (const key of summaryKeys) slot[key] += count(outcome.recordsSummary?.[key]);
  };
  // The server's own mark on a board row whose backtest did not use stop-first fills.
  const takeProfitFirst = combo => Array.isArray(combo.processing?.reasons) && combo.processing.reasons.includes("intrabar-take-profit-first");
  const files = await journalFiles();
  const overall = tally();
  for (const file of files.slice(0, 3)) for await (const event of journalEvents(file)) add(overall, event);
  // The same sums for each of the newest server processes, so a deploy can be compared with
  // the one before it. A process writes one journal file, named after its start time.
  const processes = files
    .map(file => ({ file, startedAtMs: Number(/^trader-(\d{13})\.jsonl$/.exec(path.basename(file.name))?.[1] ?? NaN) }))
    .filter(entry => Number.isFinite(entry.startedAtMs))
    .sort((a, b) => b.startedAtMs - a.startedAtMs)
    .slice(0, 12);
  const byProcess = [];
  for (const [index, { file, startedAtMs }] of processes.entries()) {
    const own = tally();
    for await (const event of journalEvents(file)) add(own, event);
    // A process ended when the next one started; the newest is still running.
    const endedAtMs = index === 0 ? null : processes[index - 1].startedAtMs;
    // Combos on the board today that were created while this process ran, and how many of
    // them were backtested with take-profit-first intrabar fills, which adoption refuses.
    const created = result.leaderboard?.error ? null : boardCombos.filter(combo => finite(combo.createdAtMs) && combo.createdAtMs >= startedAtMs && (endedAtMs == null || combo.createdAtMs < endedAtMs));
    byProcess.push({
      startedAtMs, endedAtMs, partial: file.size > journalTailBytes, fromMs: own.fromMs, toMs: own.toMs,
      boardCombosCreated: created?.length ?? null, boardCombosCreatedTakeProfitFirst: created?.filter(takeProfitFirst).length ?? null,
      byAttempt: Object.fromEntries(own.attempts),
    });
  }
  // Trial counts as last stored, one small text file per symbol and interval; the
  // server decays them linearly over the backtest window when it reads them.
  const trialCounts = async () => {
    if (!env.TRADER_STATE_DIR) return null;
    const directory = path.join(env.TRADER_STATE_DIR, "optimizer");
    let names;
    try { names = await readdir(directory); } catch (error) { if (error?.code === "ENOENT") return { scopes: 0 }; throw error; }
    const scopes = [];
    for (const name of names) {
      const match = /^auto-trials-([A-Za-z0-9_-]{1,60})\.count$/.exec(name);
      if (!match || (await stat(path.join(directory, name))).size > 256) continue;
      const [countRaw = "", atRaw = ""] = (await readFile(path.join(directory, name), "utf8")).trim().split(/\s+/);
      const stored = Number(countRaw), at = Number(atRaw);
      if (countRaw === "" || !Number.isFinite(stored) || stored < 0) continue;
      scopes.push({ scope: match[1], storedTrials: Math.ceil(stored), ageHours: atRaw !== "" && Number.isFinite(at) ? rounded(Math.max(0, Date.now() - at) / 3600000) : null });
    }
    if (scopes.length === 0) return { scopes: 0 };
    scopes.sort((a, b) => b.storedTrials - a.storedTrials);
    const storedTrials = quantiles(scopes.map(scope => scope.storedTrials), value => value);
    // sqrt(2 ln N): the haircut in standard errors of the fold mean, per unit of scale.
    const standardErrors = trials => trials > 1 ? rounded(Math.sqrt(2 * Math.log(trials))) : 0;
    return { scopes: scopes.length, storedTrials, haircutStandardErrors: { median: standardErrors(storedTrials.median), max: standardErrors(storedTrials.max) }, largest: scopes.slice(0, 12) };
  };
  // Leaderboard combos created in the last days: tiers and, for those that carry a
  // walk-forward summary, the Sharpe mean's margin over the floor in units of the fold
  // dispersion (marginOverStd). A combo stores the fold count it requested, not the one
  // the backtest evaluated, which can be lower; so the margin in standard errors is only
  // given at the requested count, the most the true margin of a combo above the floor
  // can be. It can show that the haircut was not applied, never that it was.
  const floor = gate.minWfSharpeMean ?? 0.3;
  const recentAdmissions = days => {
    const since = Date.now() - days * 86400000;
    const recent = boardCombos.filter(combo => finite(combo.createdAtMs) && combo.createdAtMs >= since);
    const tiers = {};
    for (const combo of recent) { const tier = safeText(combo.processing?.tier ?? "unknown").slice(0, 30); tiers[tier] = (tiers[tier] ?? 0) + 1; }
    const means = [], deviations = [], margins = [], requestedFolds = [], marginsAtRequestedFolds = [];
    for (const combo of recent) {
      const mean = combo.metrics?.walkForwardSummary?.sharpeMean, deviation = combo.metrics?.walkForwardSummary?.sharpeStd;
      if (!finite(mean) || !finite(deviation) || deviation < 0) continue;
      means.push(mean);
      deviations.push(deviation);
      if (deviation === 0) continue;
      margins.push((mean - floor) / deviation);
      const folds = combo.params?.walkForwardFolds;
      if (!finite(folds) || folds < 1) continue;
      requestedFolds.push(folds);
      marginsAtRequestedFolds.push((mean - floor) / deviation * Math.sqrt(folds));
    }
    return {
      days, count: recent.length, tiers, takeProfitFirst: recent.filter(takeProfitFirst).length, withWalkForward: means.length, sharpeMean: quantiles(means), sharpeStd: quantiles(deviations),
      marginOverStd: quantiles(margins), requestedFolds: quantiles(requestedFolds, value => value), marginInStandardErrorsAtRequestedFolds: quantiles(marginsAtRequestedFolds),
    };
  };
  return {
    gate, runs: { fromMs: overall.fromMs, toMs: overall.toMs, byAttempt: Object.fromEntries(overall.attempts), byProcess }, trialCounts: await trialCounts(),
    wfFloor: floor, recentAdmissions: result.leaderboard?.error ? null : [1, 7, 30].map(recentAdmissions),
  };
});
await attempt("processes", async () => {
  const matches = [];
  for (const pid of await readdir("/proc")) {
    if (!/^\d+$/.test(pid)) continue;
    try {
      const args = (await readFile(`/proc/${pid}/cmdline`, "utf8")).split("\0");
      if (!args.some(arg => /optimizer|trader-hs|backtest/.test(arg))) continue;
      const status = await readFile(`/proc/${pid}/status`, "utf8");
      matches.push({ pid: Number(pid), executable: path.basename(args[0]), optimizer: args.some(arg => /optimizer/.test(arg)), backtest: args.some(arg => /backtest/.test(arg)), rss: status.match(/^VmRSS:\s*(.*)$/m)?.[1] });
    } catch { /* Process exited. */ }
  }
  return matches;
});
await attempt("memory", async () => {
  const current = Number((await readFile("/sys/fs/cgroup/memory.current", "utf8")).trim());
  const limit = (await readFile("/sys/fs/cgroup/memory.max", "utf8")).trim();
  const events = Object.fromEntries((await readFile("/sys/fs/cgroup/memory.events", "utf8")).trim().split("\n").map(line => {
    const [name, count] = line.split(/\s+/);
    return [name, Number(count)];
  }));
  return { currentBytes: current, limitBytes: limit === "max" ? null : Number(limit), events };
});
// GHC heap gauges from /metrics (empty when the binary runs without +RTS -T).
await attempt("ghcHeap", async () => {
  const response = await fetch(apiBase + "/metrics", { headers, signal: AbortSignal.timeout(30000) });
  if (!response.ok) throw Error(`HTTP ${response.status} on /metrics`);
  const text = await response.text();
  return Object.fromEntries(text.split("\n").map(line => line.match(/^trader_ghc_([a-z_]+) (\d+)$/)).filter(Boolean).map(m => [m[1], Number(m[2])]));
});
console.log(JSON.stringify(result));
