import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { mkdir, mkdtemp, readFile, rm, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

// The inspection script runs inside the API container, piped to `node
// --input-type=module` over SSH. These tests run it the same way against a local
// stand-in for the API, a journal directory and a state directory.
const script = fileURLToPath(new URL("../.github/inspect-hetzner-operations.mjs", import.meta.url));
const secrets = { BINANCE_API_KEY: "fixture-binance-key-0001", BINANCE_API_SECRET: "fixture-binance-secret-0002", TRADER_API_TOKEN: "fixture-api-token-0003" };
const hour = 3600000;
const day = 24 * hour;

const summary = fields => ({
  records: 0, eligible: 0, activityFiltered: 0, exposureFiltered: 0, openThresholdFiltered: 0, minEdgeFiltered: 0,
  sharpeFiltered: 0, calmarFiltered: 0, walkForwardMissing: 0, walkForwardSharpeMeanFiltered: 0,
  walkForwardSharpeStdFiltered: 0, recoveryFiltered: 0, timeouts: 0, ...fields,
});
// `newest` is the board's newest creation time before and after the merge, as the server journals it.
const outcome = (type, atMs, attempt, admittedCount, fields, newest = {}) => ({
  type, atMs,
  details: { symbol: "BTCUSDT", interval: "6h", attempt, admission: { beforeCount: 10, afterCount: 10 + admittedCount, admittedCount, ...newest }, recordsSummary: summary(fields) },
});
// One per-attempt slot of `optimizerSelection.runs`.
const slot = fields => ({ runs: 0, runsWithAdmission: 0, runsWithEligible: 0, runsWithNewerCombo: 0, failedRuns: 0, mergeFailedRuns: 0, admitted: 0, ...summary(fields) });
const recovering = { code: 503, body: { status: "recovering_positions", ready: false, draining: false, botRecoveryReady: false } };
const readyNow = { code: 200, body: { status: "ready", ready: true, draining: false, botRecoveryReady: true } };
// `reasons` are the server's adoption blockers; take-profit-first rows carry `takeProfitFirst`.
const takeProfitFirst = ["intrabar-take-profit-first"];
const combo = (uuid, createdAtMs, tier, sharpeMean, sharpeStd, walkForwardFolds, reasons = []) => ({
  uuid, createdAtMs, finalEquity: 1.05, objective: "sharpe", processing: { tier, validatedScore: 0.1, reasons },
  params: { binanceSymbol: "BTCUSDT", method: "ta_regime_switch", interval: "6h", bars: 4936, walkForwardFolds },
  metrics: { tradeCount: 40, ...(sharpeMean == null ? {} : { walkForwardSummary: { sharpeMean, sharpeStd } }) },
});

// `journalLines` holds one entry per journal file, oldest first: either its lines, or
// `{ startedAtMs, lines }` to name the file after its process start as the server does.
// `readyAnswers` are the successive answers of `/ready`; the last one repeats.
// `boardAnswers` are the successive answers of `/optimizer/combos`, the last one repeating:
// `combos`, how long ago the body was built (`builtAgoMs`, null for a body that does not say),
// its `etag`, whether the server marks it `stale`, or a failing `code`. Without them the board
// is `combos`, built on request.
async function inspect({ role, journalLines, countFiles, combos, environment = {}, stateDir = true, readyAnswers = [readyNow], boardAnswers = combos ? [{ combos }] : [{ code: 500 }] }) {
  const root = await mkdtemp(path.join(tmpdir(), "hetzner-inspection-"));
  const requests = [];
  const boardRequests = [];
  let readyCalls = 0;
  const server = createServer((request, response) => {
    requests.push(`${request.method} ${request.url}`);
    const answer = (code, body) => { response.writeHead(code, { "content-type": "application/json" }); response.end(typeof body === "string" ? body : JSON.stringify(body)); };
    const json = body => answer(200, body);
    if (request.headers.authorization !== "Bearer " + secrets.TRADER_API_TOKEN) { response.writeHead(401); response.end(); return; }
    if (request.url === "/health") json({ ready: true, status: "ok" });
    else if (request.url === "/ready") { const { code, body } = readyAnswers[Math.min(readyCalls, readyAnswers.length - 1)]; readyCalls += 1; answer(code, body); }
    else if (request.url === "/bot/status?tail=1") json({ multi: true, bots: [], portfolioSelector: { mode: "shadow" } });
    else if (request.url === "/optimizer/combos") {
      const board = boardAnswers[Math.min(boardRequests.length, boardAnswers.length - 1)];
      const validator = request.headers["if-none-match"] ?? null;
      const marks = { ...(board.etag ? { etag: board.etag } : {}), ...(board.stale ? { "x-top-combos-stale": "1" } : {}) };
      // As the server does: a validator that names the body it holds gets 304 and no body.
      const code = board.code ?? (board.etag && validator === board.etag ? 304 : 200);
      boardRequests.push({ validator, code });
      if (code === 304) { response.writeHead(304, marks); response.end(); }
      else if (code !== 200) answer(code, { error: "unavailable" });
      else { response.writeHead(200, { "content-type": "application/json", ...marks }); response.end(JSON.stringify({ ...(board.builtAgoMs === null ? {} : { generatedAtMs: Date.now() - (board.builtAgoMs ?? 0) }), combos: board.combos })); }
    }
    else if (request.url === "/binance/keys") json({ market: "futures", testnet: false, signed: { ok: true }, tradeTest: { ok: true } });
    else if (request.url === "/metrics") { response.writeHead(200, { "content-type": "text/plain" }); response.end("trader_ghc_live_bytes 123\n"); }
    else { response.writeHead(404); response.end(); }
  });
  try {
    await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
    const journal = path.join(root, "journal");
    await mkdir(journal, { recursive: true });
    for (const [index, entry] of journalLines.entries()) {
      const lines = Array.isArray(entry) ? entry : entry.lines;
      const file = path.join(journal, `trader-${Array.isArray(entry) ? index : entry.startedAtMs}.jsonl`);
      await writeFile(file, lines.map(line => typeof line === "string" ? line : JSON.stringify(line)).join("\n") + "\n");
      // Later files are newer, as on the server.
      await utimes(file, new Date(Date.now() - (journalLines.length - index) * 60000), new Date(Date.now() - (journalLines.length - index) * 60000));
    }
    if (stateDir) await mkdir(path.join(root, "state"), { recursive: true });
    if (stateDir && countFiles) {
      await mkdir(path.join(root, "state", "optimizer"));
      for (const [name, text] of Object.entries(countFiles)) await writeFile(path.join(root, "state", "optimizer", name), text);
    }
    const child = spawn(process.execPath, ["--input-type=module"], {
      stdio: ["pipe", "pipe", "pipe"],
      // Only the fixture environment: the script redacts every secret-looking variable it sees.
      env: {
        PATH: process.env.PATH ?? "", ...secrets, TRADER_SERVER_ROLE: role, TRADER_JOURNAL_DIR: journal,
        ...(stateDir ? { TRADER_STATE_DIR: path.join(root, "state") } : {}),
        TRADER_INSPECT_API_PORT: String(server.address().port), ...environment,
      },
    });
    let stdout = "", stderr = "";
    child.stdout.on("data", chunk => { stdout += chunk; });
    child.stderr.on("data", chunk => { stderr += chunk; });
    child.stdin.end(await readFile(script));
    const code = await new Promise((resolve, reject) => child.once("error", reject).once("close", resolve));
    assert.equal(code, 0, stderr);
    for (const value of Object.values(secrets)) assert.ok(!stdout.includes(value), "the report must not contain credentials");
    return { report: JSON.parse(stdout), requests, boardRequests };
  } finally {
    await new Promise(resolve => server.close(resolve));
    await rm(root, { recursive: true, force: true });
  }
}

test("research inspection reports how selective the optimizer's admission gates are", async () => {
  const now = Date.now();
  const { report } = await inspect({
    role: "research",
    environment: {
      TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN: "0.3", TRADER_OPTIMIZER_MAX_WF_SHARPE_STD: "1.5", TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT: "1.0",
      TRADER_OPTIMIZER_HYPERBAND: "true", TRADER_OPTIMIZER_HYPERBAND_SEED_BUDGET: "0.35",
    },
    journalLines: [
      [
        outcome("optimizer.auto.no_admission", now - 5 * hour, "primary", 0, { records: 4, walkForwardSharpeMeanFiltered: 3, recoveryFiltered: 3, timeouts: 1 }),
        outcome("optimizer.auto.no_admission", now - 4 * hour, "discovery-recovery", 0, { records: 6, activityFiltered: 2, walkForwardSharpeMeanFiltered: 4, recoveryFiltered: 6 }),
        // Failed outcomes carry the attempt and the summary at the top level; their trials still count.
        { type: "optimizer.auto.run_failed", atMs: now - 6 * hour, attempt: "primary", symbol: "ETHUSDT", error: "exit 1", recordsSummary: summary({ records: 2, timeouts: 2 }) },
        { type: "optimizer.auto.merge_failed", atMs: now - 4.5 * hour, attempt: "discovery-recovery", symbol: "ETHUSDT", error: "merge exit 1", recordsSummary: summary({ records: 6, eligible: 1, sharpeFiltered: 5, recoveryFiltered: 5 }) },
      ],
      [
        outcome("optimizer.auto.admitted", now - 3 * hour, "primary", 2, { records: 4, eligible: 2, minEdgeFiltered: 1, walkForwardSharpeStdFiltered: 1, recoveryFiltered: 2 }),
        // Malformed or hostile fields count as zero and unknown labels share one bucket.
        { type: "optimizer.auto.admitted", atMs: now - 2 * hour, details: { attempt: "constructor", admission: { admittedCount: "3" }, recordsSummary: { records: -5, eligible: "1", walkForwardSharpeMeanFiltered: null } } },
        { type: "optimizer.auto.no_admission", atMs: "soon", details: { attempt: "Not A Label" } },
        { type: "optimizer.auto.no_admission", atMs: now - hour, details: "not an object" },
        { type: "optimizer.combos.backtest", atMs: now - hour, symbol: "BTCUSDT", objective: "sharpe", payload: { nested: true } },
        { type: "server.start", atMs: now - 7 * hour },
        "not json", "null", "7", "",
      ],
    ],
    countFiles: {
      "auto-trials-BTCUSDT-6h.count": `400.5 ${now - hour}`,
      "auto-trials-ETHUSDT-1d.count": "12",
      "auto-trials-SOLUSDT-6h.count": "not-a-number 1",
      "auto-trials-big.count": "9".repeat(300),
      "auto-BTCUSDT-6h.csv": "openTime,close\n1,2\n",
    },
    combos: [
      combo("a", now - 2 * hour, "deployable", 1.3, 0.5, 4),
      combo("b", now - 3 * day, "candidate", 0.9, 0.3, 9, takeProfitFirst),
      combo("c", now - 20 * day, "candidate", 0.5, 0, 5),
      combo("d", now - 25 * day, "raw", null, null, 5, ["below-min-activity", ...takeProfitFirst]),
      combo("e", now - 60 * day, "deployable", 5, 0.1, 5, takeProfitFirst),
    ],
  });

  for (const [key, value] of Object.entries({
    TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN: "0.3", TRADER_OPTIMIZER_MAX_WF_SHARPE_STD: "1.5", TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT: "1.0",
    // The settings that decide how many walk-forward folds a trial runs, and the readiness cycle.
    TRADER_OPTIMIZER_HYPERBAND: "true", TRADER_OPTIMIZER_HYPERBAND_SEED_BUDGET: "0.35", TRADER_BOT_COMBOS_POLL_SEC: null,
  })) {
    assert.equal(report.configuration[key], value);
  }

  // The journal report is unchanged by the shared reader: every event is counted by
  // type and optimizer rows keep only their top-level scalar fields.
  assert.deepEqual(report.journal.counts, {
    "optimizer.auto.no_admission": 4, "optimizer.auto.run_failed": 1, "optimizer.auto.merge_failed": 1, "optimizer.auto.admitted": 2,
    "optimizer.combos.backtest": 1, "server.start": 1, unknown: 1,
  });
  assert.deepEqual(report.journal.files.map(file => file.name), ["trader-1.jsonl", "trader-0.jsonl"]);
  assert.deepEqual(report.journal.recent.find(row => row.type === "optimizer.combos.backtest"), { type: "optimizer.combos.backtest", atMs: now - hour, symbol: "BTCUSDT", objective: "sharpe" });
  assert.equal(report.journal.recent.length, 9);

  const selection = report.optimizerSelection;
  assert.deepEqual(selection.gate, { minWfSharpeMean: 0.3, maxWfSharpeStd: 1.5, trialsHaircut: 1 });
  assert.equal(selection.runs.fromMs, now - 6 * hour);
  assert.equal(selection.runs.toMs, now - hour);
  assert.deepEqual(Object.keys(selection.runs.byAttempt).sort(), ["constructor", "discovery-recovery", "primary", "unknown"]);
  // Two merged runs plus the failed one's two trials.
  assert.deepEqual(selection.runs.byAttempt.primary, slot({
    runs: 2, runsWithAdmission: 1, runsWithEligible: 1, failedRuns: 1, admitted: 2,
    records: 10, eligible: 2, minEdgeFiltered: 1, walkForwardSharpeMeanFiltered: 3, walkForwardSharpeStdFiltered: 1, recoveryFiltered: 5, timeouts: 3,
  }));
  // One merged run plus the six trials of the run whose merge failed: its eligible trial
  // is summed, but a run that did not merge is not a run with an eligible trial.
  assert.deepEqual(selection.runs.byAttempt["discovery-recovery"], slot({
    runs: 1, mergeFailedRuns: 1,
    records: 12, eligible: 1, activityFiltered: 2, sharpeFiltered: 5, walkForwardSharpeMeanFiltered: 4, recoveryFiltered: 11,
  }));
  assert.deepEqual(selection.runs.byAttempt.constructor, slot({ runs: 1, runsWithAdmission: 1 }));
  assert.deepEqual(selection.runs.byAttempt.unknown, slot({ runs: 2 }));
  // Files that are not named after a process start are not listed as processes.
  assert.deepEqual(selection.runs.byProcess, []);
  // A ready server is sampled once. The wait it would have had is two default cycles plus ten seconds.
  assert.deepEqual(report.ready, { status: "ready", ready: true, draining: false, botRecoveryReady: true, samples: 1, waitMs: 70000, notReady: {} });

  const counts = selection.trialCounts;
  assert.equal(counts.scopes, 2);
  assert.deepEqual(counts.storedTrials, { min: 12, p10: 12, median: 401, max: 401 });
  assert.deepEqual(counts.haircutStandardErrors, { median: Number(Math.sqrt(2 * Math.log(401)).toPrecision(4)), max: Number(Math.sqrt(2 * Math.log(401)).toPrecision(4)) });
  assert.deepEqual(counts.largest.map(scope => [scope.scope, scope.storedTrials]), [["BTCUSDT-6h", 401], ["ETHUSDT-1d", 12]]);
  assert.ok(counts.largest[0].ageHours >= 1 && counts.largest[0].ageHours < 1.1);
  assert.equal(counts.largest[1].ageHours, null);

  assert.equal(selection.wfFloor, 0.3);
  const [lastDay, lastWeek, lastMonth] = selection.recentAdmissions;
  assert.deepEqual(lastDay, {
    days: 1, count: 1, tiers: { deployable: 1 }, takeProfitFirst: 0, withWalkForward: 1,
    sharpeMean: { min: 1.3, p10: 1.3, median: 1.3, max: 1.3 }, sharpeStd: { min: 0.5, p10: 0.5, median: 0.5, max: 0.5 },
    marginOverStd: { min: 2, p10: 2, median: 2, max: 2 }, requestedFolds: { min: 4, p10: 4, median: 4, max: 4 },
    marginInStandardErrorsAtRequestedFolds: { min: 4, p10: 4, median: 4, max: 4 },
  });
  assert.deepEqual([lastWeek.days, lastWeek.count, lastWeek.takeProfitFirst, lastWeek.withWalkForward], [7, 2, 1, 2]);
  assert.deepEqual(lastWeek.tiers, { deployable: 1, candidate: 1 });
  assert.deepEqual(lastWeek.marginOverStd, { min: 2, p10: 2, median: 2, max: 2 });
  assert.deepEqual(lastWeek.requestedFolds, { min: 4, p10: 4, median: 9, max: 9 });
  assert.deepEqual(lastWeek.marginInStandardErrorsAtRequestedFolds, { min: 4, p10: 4, median: 6, max: 6 });
  // A combo without fold dispersion has no margin; one without a summary is only counted.
  assert.deepEqual([lastMonth.days, lastMonth.count, lastMonth.takeProfitFirst, lastMonth.withWalkForward], [30, 4, 2, 3]);
  assert.deepEqual(lastMonth.tiers, { deployable: 1, candidate: 2, raw: 1 });
  assert.deepEqual(lastMonth.sharpeStd, { min: 0, p10: 0, median: 0.3, max: 0.5 });
  assert.deepEqual(lastMonth.marginOverStd, { min: 2, p10: 2, median: 2, max: 2 });
  assert.deepEqual(lastMonth.requestedFolds, { min: 4, p10: 4, median: 9, max: 9 });
});

test("trading inspection reports the selection section without optimizer state", async () => {
  const now = Date.now();
  const { report, requests } = await inspect({
    role: "trading",
    stateDir: false,
    journalLines: [[{ type: "bot.order", atMs: now - hour, symbol: "BTCUSDT", event: { opSide: "BUY", order: { sent: true, side: "BUY", status: "FILLED", executedQty: 1, message: "Order sent." } } }]],
    combos: [combo("a", now - 2 * day, "deployable", 0.2, 0.4, 4)],
  });

  assert.equal(report.role, "trading");
  assert.equal(report.configuration.TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT, null);
  assert.deepEqual(report.journal.counts, { "bot.order": 1 });
  assert.deepEqual(report.replay.totals, { pins: 0, failed: 0, replayBars: 0, comparedBars: 0, agreeingBars: 0, replayEntries: 0, liveEntries: 0, liveOrderEvents: 0 });
  assert.ok(requests.includes("POST /binance/keys"));

  const selection = report.optimizerSelection;
  assert.deepEqual(selection.gate, { minWfSharpeMean: null, maxWfSharpeStd: null, trialsHaircut: null });
  assert.deepEqual(selection.runs, { fromMs: null, toMs: null, byAttempt: {}, byProcess: [] });
  assert.equal(selection.trialCounts, null);
  // Without a configured floor the code default applies; a combo below it shows a negative margin.
  assert.equal(selection.wfFloor, 0.3);
  assert.deepEqual(selection.recentAdmissions.map(window => window.count), [0, 1, 1]);
  assert.deepEqual(selection.recentAdmissions[1].marginOverStd, { min: -0.25, p10: -0.25, median: -0.25, max: -0.25 });
  assert.deepEqual(selection.recentAdmissions[1].marginInStandardErrorsAtRequestedFolds, { min: -0.5, p10: -0.5, median: -0.5, max: -0.5 });
});

test("a missing or empty optimizer directory reports no trial counts", async () => {
  const empty = await inspect({ role: "research", journalLines: [[]], combos: [], countFiles: {} });
  assert.deepEqual(empty.report.optimizerSelection.trialCounts, { scopes: 0 });
  const { report } = await inspect({ role: "research", journalLines: [[]], combos: [] });
  assert.deepEqual(report.optimizerSelection.trialCounts, { scopes: 0 });
  assert.deepEqual(report.optimizerSelection.recentAdmissions.map(window => window.count), [0, 0, 0]);
  assert.deepEqual(report.journal.counts, {});
});

test("optimizer runs are summed for each of the newest twelve server processes", async () => {
  const now = Date.now();
  // Fourteen processes six hours apart, oldest first; the two oldest are beyond the twelve listed.
  const starts = Array.from({ length: 14 }, (_, index) => now - (14 - index) * 6 * hour);
  const lines = starts.map(startedAtMs => [{ type: "server.start", atMs: startedAtMs }]);
  lines[1].push(outcome("optimizer.auto.admitted", starts[1] + hour, "primary", 4, { records: 4, eligible: 4 }, { newestBeforeMs: null, newestAfterMs: starts[1] + hour }));
  // The oldest listed process started from an empty board.
  lines[2].push(outcome("optimizer.auto.admitted", starts[2] + hour, "discovery-recovery", 1, { records: 6, eligible: 1, activityFiltered: 5, recoveryFiltered: 5 }, { newestBeforeMs: null, newestAfterMs: starts[2] + hour }));
  // The fourth newest process is listed, but it is outside the newest three files that `byAttempt` sums.
  lines[10].push(outcome("optimizer.auto.no_admission", starts[10] + hour, "primary", 0, { records: 4, activityFiltered: 4, recoveryFiltered: 4 }, { newestBeforeMs: starts[2] + hour, newestAfterMs: starts[2] + hour }));
  // The third newest process is the oldest one `byAttempt` sums.
  lines[11].push(outcome("optimizer.auto.no_admission", starts[11] + hour, "discovery-recovery", 0, { records: 2, exposureFiltered: 2, recoveryFiltered: 2 }, { newestBeforeMs: starts[2] + hour, newestAfterMs: starts[2] + hour }));
  // A process that admitted two new trials and lost one run.
  lines[12].push(
    outcome("optimizer.auto.admitted", now - 11 * hour, "primary", 2, { records: 4, eligible: 2, sharpeFiltered: 2, recoveryFiltered: 2 }, { newestBeforeMs: now - 30 * hour, newestAfterMs: now - 11 * hour }),
    { type: "optimizer.auto.run_failed", atMs: now - 10 * hour, attempt: "primary", symbol: "ETHUSDT", error: "exit 1", recordsSummary: summary({ records: 2, timeouts: 2 }) },
  );
  // The newest process: UUIDs entered the board file, but no trial was eligible and the
  // board's newest combo did not move, or moved back.
  lines[13].push(
    outcome("optimizer.auto.admitted", now - 5 * hour, "primary", 3, { records: 4, activityFiltered: 3, exposureFiltered: 1, recoveryFiltered: 4 }, { newestBeforeMs: now - 11 * hour, newestAfterMs: now - 11 * hour }),
    outcome("optimizer.auto.no_admission", now - 4 * hour, "discovery-recovery", 0, { records: 6, activityFiltered: 4, walkForwardSharpeMeanFiltered: 2, recoveryFiltered: 6 }, { newestBeforeMs: now - 11 * hour, newestAfterMs: now - 12 * hour }),
  );
  const journalLines = starts.map((startedAtMs, index) => ({ startedAtMs, lines: lines[index] }));
  const { report } = await inspect({
    role: "research",
    journalLines,
    combos: [
      combo("in-newest", now - hour, "candidate", 1, 0.5, 4),
      // A combo created at the instant a process started belongs to that process.
      combo("at-start", starts[13], "candidate", 1, 0.5, 4),
      combo("in-previous-a", now - 11 * hour, "candidate", 1, 0.5, 4, takeProfitFirst),
      combo("in-previous-b", now - 7 * hour, "candidate", 1, 0.5, 4),
      combo("in-oldest-listed", starts[2] + hour, "candidate", 1, 0.5, 4, takeProfitFirst),
      combo("before-listed", starts[1] + hour, "candidate", 1, 0.5, 4, takeProfitFirst),
      combo("undated", null, "raw", null, null, 4),
    ],
  });

  const { runs } = report.optimizerSelection;
  const listed = starts.slice(2).reverse();
  assert.deepEqual(runs.byProcess.map(process => process.startedAtMs), listed);
  assert.deepEqual(runs.byProcess.map(process => process.endedAtMs), [null, ...listed.slice(0, -1)]);
  assert.ok(runs.byProcess.every(process => process.partial === false));

  const newestProcess = {
    primary: slot({ runs: 1, runsWithAdmission: 1, admitted: 3, records: 4, activityFiltered: 3, exposureFiltered: 1, recoveryFiltered: 4 }),
    "discovery-recovery": slot({ runs: 1, records: 6, activityFiltered: 4, walkForwardSharpeMeanFiltered: 2, recoveryFiltered: 6 }),
  };
  assert.deepEqual(runs.byProcess[0], { startedAtMs: starts[13], endedAtMs: null, partial: false, fromMs: now - 5 * hour, toMs: now - 4 * hour, boardCombosCreated: 2, boardCombosCreatedTakeProfitFirst: 0, byAttempt: newestProcess });
  assert.deepEqual(runs.byProcess[1], {
    startedAtMs: starts[12], endedAtMs: starts[13], partial: false, fromMs: now - 11 * hour, toMs: now - 10 * hour, boardCombosCreated: 2, boardCombosCreatedTakeProfitFirst: 1,
    byAttempt: { primary: slot({ runs: 1, runsWithAdmission: 1, runsWithEligible: 1, runsWithNewerCombo: 1, failedRuns: 1, admitted: 2, records: 6, eligible: 2, sharpeFiltered: 2, recoveryFiltered: 2, timeouts: 2 }) },
  });
  const thirdNewest = slot({ runs: 1, records: 2, exposureFiltered: 2, recoveryFiltered: 2 });
  assert.deepEqual(runs.byProcess[2], { startedAtMs: starts[11], endedAtMs: starts[12], partial: false, fromMs: starts[11] + hour, toMs: starts[11] + hour, boardCombosCreated: 0, boardCombosCreatedTakeProfitFirst: 0, byAttempt: { "discovery-recovery": thirdNewest } });
  // A process that never ran the optimizer is still listed.
  assert.deepEqual(runs.byProcess[4], { startedAtMs: starts[9], endedAtMs: starts[10], partial: false, fromMs: null, toMs: null, boardCombosCreated: 0, boardCombosCreatedTakeProfitFirst: 0, byAttempt: {} });
  assert.deepEqual(runs.byProcess[3], {
    startedAtMs: starts[10], endedAtMs: starts[11], partial: false, fromMs: starts[10] + hour, toMs: starts[10] + hour, boardCombosCreated: 0, boardCombosCreatedTakeProfitFirst: 0,
    byAttempt: { primary: slot({ runs: 1, records: 4, activityFiltered: 4, recoveryFiltered: 4 }) },
  });
  assert.deepEqual(runs.byProcess[11], {
    startedAtMs: starts[2], endedAtMs: starts[3], partial: false, fromMs: starts[2] + hour, toMs: starts[2] + hour, boardCombosCreated: 1, boardCombosCreatedTakeProfitFirst: 1,
    byAttempt: { "discovery-recovery": slot({ runs: 1, runsWithAdmission: 1, runsWithEligible: 1, runsWithNewerCombo: 1, admitted: 1, records: 6, eligible: 1, activityFiltered: 5, recoveryFiltered: 5 }) },
  });
  // The combo created before the oldest listed process and the undated one belong to none.
  assert.equal(runs.byProcess.reduce((sum, process) => sum + process.boardCombosCreated, 0), 5);
  assert.equal(runs.byProcess.reduce((sum, process) => sum + process.boardCombosCreatedTakeProfitFirst, 0), 2);

  // `byAttempt` still covers the newest three files.
  assert.deepEqual([runs.fromMs, runs.toMs], [starts[11] + hour, now - 4 * hour]);
  assert.deepEqual(runs.byAttempt, {
    primary: slot({ runs: 2, runsWithAdmission: 2, runsWithEligible: 1, runsWithNewerCombo: 1, failedRuns: 1, admitted: 5, records: 10, eligible: 2, activityFiltered: 3, exposureFiltered: 1, sharpeFiltered: 2, recoveryFiltered: 6, timeouts: 2 }),
    "discovery-recovery": slot({ runs: 2, records: 8, activityFiltered: 4, exposureFiltered: 2, walkForwardSharpeMeanFiltered: 2, recoveryFiltered: 8 }),
  });

  // Without a leaderboard there is no board to date the combos of a process from.
  const boardless = await inspect({ role: "research", journalLines: journalLines.slice(-2), combos: null });
  assert.equal(boardless.report.leaderboard.error.message, "HTTP 500 on /optimizer/combos");
  assert.deepEqual(boardless.report.optimizerSelection.runs.byProcess.map(process => [process.boardCombosCreated, process.boardCombosCreatedTakeProfitFirst]), [[null, null], [null, null]]);
  assert.deepEqual(boardless.report.optimizerSelection.runs.byProcess[0].byAttempt, newestProcess);
  assert.equal(boardless.report.optimizerSelection.recentAdmissions, null);
});

test("readiness is polled across a position scan window", async () => {
  const { report, requests } = await inspect({ role: "trading", stateDir: false, journalLines: [[]], combos: [], readyAnswers: [recovering, recovering, readyNow] });
  assert.deepEqual(report.ready, { status: "ready", ready: true, draining: false, botRecoveryReady: true, samples: 3, waitMs: 70000, notReady: { recovering_positions: 2 } });
  assert.equal(requests.filter(line => line === "GET /ready").length, 3);
});

test("readiness that does not hold within the wait is reported as not ready", async () => {
  const trading = { role: "trading", stateDir: false, journalLines: [[]], combos: [] };
  // A zero wait takes one sample.
  const once = await inspect({ ...trading, environment: { TRADER_INSPECT_READY_WAIT_MS: "0" }, readyAnswers: [recovering, readyNow] });
  assert.deepEqual(once.report.ready, { status: "recovering_positions", ready: false, draining: false, botRecoveryReady: false, samples: 1, waitMs: 0, notReady: { recovering_positions: 1 } });
  const waited = await inspect({ ...trading, environment: { TRADER_INSPECT_READY_WAIT_MS: "1500" }, readyAnswers: [recovering] });
  assert.equal(waited.report.ready.ready, false);
  assert.ok(waited.report.ready.samples >= 2);
  assert.deepEqual(waited.report.ready.notReady, { recovering_positions: waited.report.ready.samples });
  // An unexpected label is not copied into the report, and a 200 that does not say ready is not ready.
  const odd = await inspect({ ...trading, environment: { TRADER_INSPECT_READY_WAIT_MS: "0" }, readyAnswers: [{ code: 200, body: { status: "Not A Label", ready: "yes", draining: "no", botRecoveryReady: 1 } }] });
  assert.deepEqual(odd.report.ready, { status: "unknown", ready: false, draining: null, botRecoveryReady: null, samples: 1, waitMs: 0, notReady: { unknown: 1 } });
  // The wait follows the server's cycle: two cycles plus ten seconds, 150 s at most, and the
  // default cycle when the setting is one the server ignores.
  for (const [cycle, waitMs] of [["60", 130000], [" 45 ", 100000], ["5", 20000], ["120", 150000], ["4", 70000], ["soon", 70000], ["", 70000]]) {
    const { report } = await inspect({ ...trading, environment: { TRADER_BOT_COMBOS_POLL_SEC: cycle } });
    assert.equal(report.ready.waitMs, waitMs, `cycle ${JSON.stringify(cycle)}`);
    assert.equal(report.configuration.TRADER_BOT_COMBOS_POLL_SEC, cycle);
  }
  // Only the 503 answer is retried.
  const broken = await inspect({ ...trading, readyAnswers: [{ code: 500, body: { error: "boom" } }, readyNow] });
  assert.equal(broken.report.ready.error.message, "HTTP 500 on /ready");
  assert.equal(broken.requests.filter(line => line === "GET /ready").length, 1);
});

// A research report over one server process, a board the server built five days ago and
// still holds (`held`), and the board its rebuild gives, with one combo more.
const staleBoard = () => {
  const now = Date.now();
  const old = combo("old", now - 6 * day, "candidate", 1, 0.5, 2);
  const added = combo("added", now - hour, "deployable", 1, 0.5, 2);
  return {
    now, old, added, research: { role: "research", journalLines: [{ startedAtMs: now - 2 * day, lines: [] }] },
    held: { combos: [old], builtAgoMs: 5 * day, stale: true, etag: 'W/"held"' },
  };
};

test("a leaderboard the server marks stale is asked again until it serves a current one", async () => {
  const { now, old, added, research, held } = staleBoard();
  // The rebuild lands on the third request.
  const { report, boardRequests } = await inspect({ ...research, boardAnswers: [held, held, { combos: [old, added], etag: 'W/"rebuilt"' }] });
  // The held body is sent once: its tag is the validator of every later request.
  assert.deepEqual(boardRequests, [{ validator: null, code: 200 }, { validator: 'W/"held"', code: 304 }, { validator: 'W/"held"', code: 200 }]);
  const { ageMs, waitedMs, ...freshness } = report.leaderboard.freshness;
  assert.deepEqual(freshness, { stale: false, requests: 3, waitMs: 360000 });
  assert.ok(ageMs >= 0 && ageMs < hour, `age ${ageMs}`);
  // One second and then two between the three requests.
  assert.ok(waitedMs >= 2900 && waitedMs < 360000, `waited ${waitedMs}`);
  assert.ok(report.leaderboard.generatedAtMs >= now);
  // Everything that reads the board reads the current one.
  assert.equal(report.leaderboard.count, 2);
  assert.deepEqual(report.leaderboard.tiers, { candidate: 1, deployable: 1 });
  assert.deepEqual(report.optimizerSelection.runs.byProcess.map(process => process.boardCombosCreated), [1]);
  assert.deepEqual(report.optimizerSelection.recentAdmissions.map(entry => entry.count), [1, 2, 2]);
});

test("a leaderboard that is still stale after the wait is reported as stale", async () => {
  const { research, held } = staleBoard();
  const [once, waited] = await Promise.all([
    // A zero wait asks once.
    inspect({ ...research, environment: { TRADER_INSPECT_BOARD_WAIT_MS: "0" }, boardAnswers: [held] }),
    inspect({ ...research, environment: { TRADER_INSPECT_BOARD_WAIT_MS: "2500" }, boardAnswers: [held] }),
  ]);
  assert.deepEqual(once.boardRequests, [{ validator: null, code: 200 }]);
  const { ageMs, waitedMs, ...freshness } = once.report.leaderboard.freshness;
  assert.deepEqual(freshness, { stale: true, requests: 1, waitMs: 0 });
  assert.ok(ageMs >= 5 * day && ageMs < 5 * day + hour, `age ${ageMs}`);
  assert.ok(waitedMs >= 0 && waitedMs < 60000, `waited ${waitedMs}`);
  // The report still carries the board it was given, and says how old that board is.
  assert.equal(once.report.leaderboard.count, 1);
  assert.deepEqual(once.report.optimizerSelection.runs.byProcess.map(process => process.boardCombosCreated), [0]);
  assert.deepEqual(once.report.optimizerSelection.recentAdmissions.map(entry => entry.count), [0, 1, 1]);
  // With a wait the held body is asked for again, and is still not sent twice.
  assert.equal(waited.report.leaderboard.freshness.stale, true);
  assert.equal(waited.report.leaderboard.freshness.waitMs, 2500);
  assert.ok(waited.boardRequests.length >= 2);
  assert.equal(waited.report.leaderboard.freshness.requests, waited.boardRequests.length);
  assert.deepEqual(waited.boardRequests.slice(1), waited.boardRequests.slice(1).map(() => ({ validator: 'W/"held"', code: 304 })));
});

test("a leaderboard is current when it is not marked stale or was built after the inspection asked", async () => {
  const { old, added, research, held } = staleBoard();
  const outcomeOf = ({ report, boardRequests }) => [report.leaderboard.freshness.stale, report.leaderboard.freshness.requests, report.leaderboard.count, boardRequests];
  const [marked, unchanged, again, untagged, undated, broken] = await Promise.all([
    // Marked again as soon as it was built, because its inputs moved on meanwhile.
    inspect({ ...research, boardAnswers: [held, { combos: [old, added], stale: true, etag: 'W/"rebuilt"' }] }),
    // Old and not marked: its inputs have not changed since it was built.
    inspect({ ...research, boardAnswers: [{ ...held, stale: false }] }),
    // The body already held is the current one again: 304 without the mark.
    inspect({ ...research, boardAnswers: [held, { ...held, stale: false }] }),
    // A server that cannot fingerprint its inputs sends no tag and marks every answer.
    inspect({ ...research, boardAnswers: [{ ...held, etag: null }, { combos: [old, added], stale: true }] }),
    // A marked body that does not say when it was built cannot be shown to be newer.
    inspect({ ...research, environment: { TRADER_INSPECT_BOARD_WAIT_MS: "0" }, boardAnswers: [{ combos: [old, added], builtAgoMs: null, stale: true }] }),
    // Only the marked answer is asked again.
    inspect({ ...research, boardAnswers: [held, { code: 500 }] }),
  ]);
  assert.deepEqual(outcomeOf(marked), [false, 2, 2, [{ validator: null, code: 200 }, { validator: 'W/"held"', code: 200 }]]);
  assert.deepEqual(outcomeOf(unchanged), [false, 1, 1, [{ validator: null, code: 200 }]]);
  assert.ok(unchanged.report.leaderboard.freshness.ageMs >= 5 * day);
  assert.deepEqual(outcomeOf(again), [false, 2, 1, [{ validator: null, code: 200 }, { validator: 'W/"held"', code: 304 }]]);
  assert.deepEqual(outcomeOf(untagged), [false, 2, 2, [{ validator: null, code: 200 }, { validator: null, code: 200 }]]);
  assert.deepEqual(outcomeOf(undated), [true, 1, 2, [{ validator: null, code: 200 }]]);
  assert.equal(undated.report.leaderboard.freshness.ageMs, null);
  assert.equal(broken.report.leaderboard.error.message, "HTTP 500 on /optimizer/combos");
  assert.deepEqual(broken.boardRequests, [{ validator: null, code: 200 }, { validator: 'W/"held"', code: 500 }]);
});

// The workflow's pass/fail checks: the script it feeds to `node -` after the inspection,
// run here on a report for the trading role.
async function workflowCheck(evidence) {
  const workflow = (await readFile(new URL("../.github/workflows/hetzner-audit.yml", import.meta.url), "utf8")).split("\n");
  const from = workflow.findIndex(line => /node - .*<<'JS'$/.test(line));
  const to = workflow.findIndex((line, index) => index > from && line.trim() === "JS");
  assert.ok(from >= 0 && to > from, "the workflow's check script was not found");
  const root = await mkdtemp(path.join(tmpdir(), "hetzner-check-"));
  try {
    await writeFile(path.join(root, "evidence.json"), JSON.stringify(evidence));
    const child = spawn(process.execPath, ["-", "trading"], { cwd: root, stdio: ["pipe", "pipe", "pipe"], env: { PATH: process.env.PATH ?? "" } });
    let stdout = "", stderr = "";
    child.stdout.on("data", chunk => { stdout += chunk; });
    child.stderr.on("data", chunk => { stderr += chunk; });
    child.stdin.end(workflow.slice(from + 1, to).join("\n"));
    const code = await new Promise((resolve, reject) => child.once("error", reject).once("close", resolve));
    assert.ok(stdout.trim(), stderr);
    return { code, checks: JSON.parse(stdout.trim().split("\n").at(-1)).checks };
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}
const healthy = {
  role: "trading", health: { status: "ok", ready: true }, ready: { status: "ready", ready: true, samples: 1, notReady: {} },
  configuration: { TRADER_BOT_TRADE: "true", TRADER_BINANCE_LIVE: "true", TRADER_OPTIMIZER_ENABLED: "false" },
  leaderboard: { freshness: { stale: false, ageMs: 9000, requests: 1, waitedMs: 1800, waitMs: 360000 } },
  journal: {}, fleet: {}, replay: { totals: { failed: 0 } }, binanceTest: { signed: { ok: true }, tradeTest: { ok: true } },
};
const allTrue = { ready: true, role: true, leaderboard: true, leaderboardFresh: true, journal: true, fleet: true, replay: true, rolePolicy: true, binanceTest: true };

test("the workflow's ready check follows the polled readiness, not the single /health sample", async () => {
  assert.deepEqual(await workflowCheck(healthy), { code: 0, checks: allTrue });
  // /health sampled during a position scan, readiness observed two samples later.
  const scanWindow = { ...healthy, health: { status: "ok", ready: false }, ready: { status: "ready", ready: true, samples: 3, notReady: { recovering_positions: 2 } } };
  assert.deepEqual(await workflowCheck(scanWindow), { code: 0, checks: allTrue });
  const neverReady = { ...healthy, health: { status: "ok", ready: false }, ready: { status: "recovering_positions", ready: false, samples: 37, notReady: { recovering_positions: 37 } } };
  assert.deepEqual(await workflowCheck(neverReady), { code: 1, checks: { ...allTrue, ready: false } });
  assert.deepEqual(await workflowCheck({ ...healthy, ready: { error: { name: "Error", message: "HTTP 500 on /ready" } } }), { code: 1, checks: { ...allTrue, ready: false } });
  assert.deepEqual(await workflowCheck({ ...healthy, health: { error: { name: "TypeError", message: "fetch failed" } } }), { code: 1, checks: { ...allTrue, ready: false } });
});

test("the workflow fails a run whose leaderboard was still stale after the wait", async () => {
  const stale = { ...healthy, leaderboard: { freshness: { stale: true, ageMs: 5 * day, requests: 74, waitedMs: 358000, waitMs: 360000 } } };
  assert.deepEqual(await workflowCheck(stale), { code: 1, checks: { ...allTrue, leaderboardFresh: false } });
  // A board that could not be read, or a report that does not say, is not a current one either.
  const unread = { ...healthy, leaderboard: { error: { name: "Error", message: "HTTP 500 on /optimizer/combos" } } };
  assert.deepEqual(await workflowCheck(unread), { code: 1, checks: { ...allTrue, leaderboard: false, leaderboardFresh: false } });
  assert.deepEqual(await workflowCheck({ ...healthy, leaderboard: {} }), { code: 1, checks: { ...allTrue, leaderboardFresh: false } });
});

test("a journal larger than the tail read is marked partial", async () => {
  const now = Date.now();
  const startedAtMs = now - 20 * hour;
  // More than the 8 MiB the inspection reads from the end of a file.
  const filler = JSON.stringify({ type: "noise", atMs: now - 10 * hour, pad: "x".repeat(1000) });
  const lines = [
    outcome("optimizer.auto.admitted", now - 19 * hour, "primary", 1, { records: 4, eligible: 1, recoveryFiltered: 3 }, { newestBeforeMs: now - 30 * hour, newestAfterMs: now - 19 * hour }),
    ...Array.from({ length: 8400 }, () => filler),
    outcome("optimizer.auto.no_admission", now - hour, "primary", 0, { records: 4, activityFiltered: 4, recoveryFiltered: 4 }, { newestBeforeMs: now - 19 * hour, newestAfterMs: now - 19 * hour }),
  ];
  const { report } = await inspect({ role: "research", journalLines: [{ startedAtMs, lines }], combos: [] });
  // Only the run inside the tail is summed, and the entry says so.
  assert.deepEqual(report.optimizerSelection.runs.byProcess, [{
    startedAtMs, endedAtMs: null, partial: true, fromMs: now - hour, toMs: now - hour, boardCombosCreated: 0, boardCombosCreatedTakeProfitFirst: 0,
    byAttempt: { primary: slot({ runs: 1, records: 4, activityFiltered: 4, recoveryFiltered: 4 }) },
  }]);
  assert.ok(report.journal.files[0].size > 8 * 1024 * 1024);
});
