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
const outcome = (type, atMs, attempt, admittedCount, fields) => ({
  type, atMs,
  details: { symbol: "BTCUSDT", interval: "6h", attempt, admission: { beforeCount: 10, afterCount: 10 + admittedCount, admittedCount }, recordsSummary: summary(fields) },
});
const combo = (uuid, createdAtMs, tier, sharpeMean, sharpeStd, walkForwardFolds) => ({
  uuid, createdAtMs, finalEquity: 1.05, objective: "sharpe", processing: { tier, validatedScore: 0.1 },
  params: { binanceSymbol: "BTCUSDT", method: "ta_regime_switch", interval: "6h", bars: 4936, walkForwardFolds },
  metrics: { tradeCount: 40, ...(sharpeMean == null ? {} : { walkForwardSummary: { sharpeMean, sharpeStd } }) },
});

async function inspect({ role, journalLines, countFiles, combos, environment = {}, stateDir = true }) {
  const root = await mkdtemp(path.join(tmpdir(), "hetzner-inspection-"));
  const requests = [];
  const server = createServer((request, response) => {
    requests.push(`${request.method} ${request.url}`);
    const json = body => { response.writeHead(200, { "content-type": "application/json" }); response.end(JSON.stringify(body)); };
    if (request.headers.authorization !== "Bearer " + secrets.TRADER_API_TOKEN) { response.writeHead(401); response.end(); return; }
    if (request.url === "/health") json({ ready: true, status: "ok" });
    else if (request.url === "/ready") json({ ready: true, status: "ready" });
    else if (request.url === "/bot/status?tail=1") json({ multi: true, bots: [], portfolioSelector: { mode: "shadow" } });
    else if (request.url === "/optimizer/combos") json({ generatedAtMs: Date.now(), combos });
    else if (request.url === "/binance/keys") json({ market: "futures", testnet: false, signed: { ok: true }, tradeTest: { ok: true } });
    else if (request.url === "/metrics") { response.writeHead(200, { "content-type": "text/plain" }); response.end("trader_ghc_live_bytes 123\n"); }
    else { response.writeHead(404); response.end(); }
  });
  try {
    await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
    const journal = path.join(root, "journal");
    await mkdir(journal, { recursive: true });
    for (const [index, lines] of journalLines.entries()) {
      const file = path.join(journal, `trader-${index}.jsonl`);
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
    return { report: JSON.parse(stdout), requests };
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
      combo("b", now - 3 * day, "candidate", 0.9, 0.3, 9),
      combo("c", now - 20 * day, "candidate", 0.5, 0, 5),
      combo("d", now - 25 * day, "raw", null, null, 5),
      combo("e", now - 60 * day, "deployable", 5, 0.1, 5),
    ],
  });

  for (const [key, value] of Object.entries({ TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN: "0.3", TRADER_OPTIMIZER_MAX_WF_SHARPE_STD: "1.5", TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT: "1.0" })) {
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
  assert.deepEqual(selection.runs.byAttempt.primary, {
    runs: 2, runsWithAdmission: 1, failedRuns: 1, mergeFailedRuns: 0, admitted: 2,
    ...summary({ records: 10, eligible: 2, minEdgeFiltered: 1, walkForwardSharpeMeanFiltered: 3, walkForwardSharpeStdFiltered: 1, recoveryFiltered: 5, timeouts: 3 }),
  });
  // One merged run plus the six trials of the run whose merge failed.
  assert.deepEqual(selection.runs.byAttempt["discovery-recovery"], {
    runs: 1, runsWithAdmission: 0, failedRuns: 0, mergeFailedRuns: 1, admitted: 0,
    ...summary({ records: 12, eligible: 1, activityFiltered: 2, sharpeFiltered: 5, walkForwardSharpeMeanFiltered: 4, recoveryFiltered: 11 }),
  });
  assert.deepEqual(selection.runs.byAttempt.constructor, { runs: 1, runsWithAdmission: 1, failedRuns: 0, mergeFailedRuns: 0, admitted: 0, ...summary({}) });
  assert.deepEqual(selection.runs.byAttempt.unknown, { runs: 2, runsWithAdmission: 0, failedRuns: 0, mergeFailedRuns: 0, admitted: 0, ...summary({}) });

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
    days: 1, count: 1, tiers: { deployable: 1 }, withWalkForward: 1,
    sharpeMean: { min: 1.3, p10: 1.3, median: 1.3, max: 1.3 }, sharpeStd: { min: 0.5, p10: 0.5, median: 0.5, max: 0.5 },
    marginOverStd: { min: 2, p10: 2, median: 2, max: 2 }, requestedFolds: { min: 4, p10: 4, median: 4, max: 4 },
    marginInStandardErrorsAtRequestedFolds: { min: 4, p10: 4, median: 4, max: 4 },
  });
  assert.deepEqual([lastWeek.days, lastWeek.count, lastWeek.withWalkForward], [7, 2, 2]);
  assert.deepEqual(lastWeek.tiers, { deployable: 1, candidate: 1 });
  assert.deepEqual(lastWeek.marginOverStd, { min: 2, p10: 2, median: 2, max: 2 });
  assert.deepEqual(lastWeek.requestedFolds, { min: 4, p10: 4, median: 9, max: 9 });
  assert.deepEqual(lastWeek.marginInStandardErrorsAtRequestedFolds, { min: 4, p10: 4, median: 6, max: 6 });
  // A combo without fold dispersion has no margin; one without a summary is only counted.
  assert.deepEqual([lastMonth.days, lastMonth.count, lastMonth.withWalkForward], [30, 4, 3]);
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
  assert.deepEqual(selection.runs, { fromMs: null, toMs: null, byAttempt: {} });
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
