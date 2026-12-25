#!/usr/bin/env node

import fs from "node:fs/promises";
import { createWriteStream } from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { execFileSync, spawn } from "node:child_process";
import {
  acquireRunnerPidFile,
  buildAutoloopScratchBranchCandidates,
  buildBranchMergeCandidates,
  isAutoloopMergeBranch,
  isAutoloopRecoveryBranch,
  nextCycleSequence,
  normalizeGitBranchShortName,
  parseCycleSequence,
  parseGitStatusPaths,
  prepareShellCommand,
  releaseRunnerPidFile,
  resolveResumedCycleCount,
  selectMergeVerificationTarget,
  uniqueStrings,
  writeJsonFileAtomic,
} from "./autoloop-lib.mjs";
import { describeDiskReserveShortage } from "./autoloop-disk-reserve.mjs";

const ROOT = process.cwd();
const STATE_DIR = path.join(ROOT, ".tmp", "autoloop");
const CYCLES_DIR = path.join(STATE_DIR, "cycles");
const STATUS_FILE = path.join(STATE_DIR, "status.json");
const CURRENT_CYCLE_STATUS_FILE = path.join(STATE_DIR, "current-cycle.json");
const CYCLE_SEQUENCE_FILE = path.join(STATE_DIR, "cycle-sequence.json");
const RECOVERY_BLOCK_FILE = path.join(STATE_DIR, "recovery-block.json");
const PID_FILE = path.join(STATE_DIR, "runner.pid");
const STOP_FILE = path.join(STATE_DIR, "stop");
const RUNNER_LOG_FILE = path.join(STATE_DIR, "runner.log");
const REPO_ROOT = execFileSync('git', ['rev-parse', '--show-toplevel'], { encoding: 'utf8', cwd: ROOT }).trim();
const REPO_STATUS_FILE = process.env.TRADER_AUTOLOOP_STATUS_FILE
  ? path.resolve(process.env.TRADER_AUTOLOOP_STATUS_FILE)
  : path.join("/Users/diegosaa/.openclaw/orgs/trader-firm/runtime/trader-autoloop-live", ".tmp", "autoloop", "status.json");
const BASE_BRANCH = normalizeGitBranchShortName(process.env.AUTOLOOP_BASE_BRANCH || "main") || "main";
// Compile the reconciled base branch before pushing merged branches. A per-file
// conflict resolution (or a clean-but-semantic merge) can produce a tree that
// does not build; this gate keeps such a tree off origin/<base>. Disable with
// AUTOLOOP_MERGE_BUILD_GATE=0.
const MERGE_BUILD_GATE_ENABLED = String(process.env.AUTOLOOP_MERGE_BUILD_GATE ?? "1").trim() !== "0";
const LOOP_INTERVAL_SECONDS = clampInt(process.env.AUTOLOOP_FOREVER_INTERVAL_SECONDS, 300, 15, 86400);
const STOP_POLL_SECONDS = clampInt(process.env.AUTOLOOP_FOREVER_STOP_POLL_SECONDS, 5, 1, 60);
const STATUS_HEARTBEAT_SECONDS = clampInt(process.env.AUTOLOOP_FOREVER_STATUS_HEARTBEAT_SECONDS, 15, 5, 300);
const CHILD_ARGS = process.argv.slice(2).length > 0 ? process.argv.slice(2) : ["--method", "ta_trend", "--vol-conf-gate", "vol_conf_v1_default"];

let runnerState = {
  mode: "forever",
  pid: process.pid,
  state: "starting",
  intervalSeconds: LOOP_INTERVAL_SECONDS,
  stopPollSeconds: STOP_POLL_SECONDS,
  statusHeartbeatSeconds: STATUS_HEARTBEAT_SECONDS,
  baseBranch: BASE_BRANCH,
  root: ROOT,
  pidFile: relativePath(PID_FILE),
  stopFile: relativePath(STOP_FILE),
  runnerLogFile: relativePath(RUNNER_LOG_FILE),
  statusFile: relativePath(STATUS_FILE),
  currentCycleStatusFile: relativePath(CURRENT_CYCLE_STATUS_FILE),
  cycleSequenceFile: relativePath(CYCLE_SEQUENCE_FILE),
  recoveryBlockFile: relativePath(RECOVERY_BLOCK_FILE),
  startedAt: new Date().toISOString(),
  updatedAt: new Date().toISOString(),
  cycleCount: 0,
  childArgs: CHILD_ARGS,
};

let shutdownRequest = null;
let activeChild = null;
let statusHeartbeatTimer = null;
let runnerOwnership = null;

async function main() {
  await ensureStateDir();
  const ownership = await acquireRunnerPidFile({ filePath: PID_FILE });
  runnerOwnership = ownership.owner;
  let fatalError = null;

  try {
    await clearLaunchArtifacts();

    const resumedCycleCount = await readMaxCycleCount();
    if (resumedCycleCount > 0) {
      runnerState.cycleCount = resumedCycleCount;
      await logRunner(`resumed cycleCount from durable state = ${resumedCycleCount}`);
    }
    if (ownership.recoveredStalePaths.length > 0) {
      await logRunner(
        `recovered ${ownership.recoveredStalePaths.length} stale runner ownership file(s): ${ownership.recoveredStalePaths.map(relativePath).join(", ")}`,
      );
    }

    await logRunner(`started persistent runner with interval=${LOOP_INTERVAL_SECONDS}s`);
    await updateRunnerStatus({
      state: "idle",
      heartbeatAt: new Date().toISOString(),
      pidFileSchemaVersion: 1,
      recoveredStalePidFiles: ownership.recoveredStalePaths.map(relativePath),
    });
    installSignalHandlers();
    startStatusHeartbeat();

    while (true) {
      if (await syncStopFileState()) break;

      const block = await detectPreflightBlock();
      if (block) {
        await logRunner(`preflight blocked: ${block.reason}`);
        await updateRunnerStatus({
          state: "blocked",
          blockReason: block.reason,
          blockDetails: block.details,
          nextRunAt: futureIso(LOOP_INTERVAL_SECONDS),
        });
        if (await sleepWithStopPolling(LOOP_INTERVAL_SECONDS)) break;
        continue;
      }

      const branchSweep = await reconcileUnmergedBranchesOntoBaseBranch();
      if (!branchSweep.ok) {
        await logRunner(`branch reconciliation blocked: ${branchSweep.reason}`);
        await updateRunnerStatus({
          state: "blocked",
          blockReason: branchSweep.reason,
          blockDetails: branchSweep.details ?? [],
          lastBranchSweep: branchSweep.summary ?? null,
          nextRunAt: futureIso(LOOP_INTERVAL_SECONDS),
        });
        if (await sleepWithStopPolling(LOOP_INTERVAL_SECONDS)) break;
        continue;
      }

      const cycleIndex = await reserveNextCycleIndex();
      const cycleStamp = new Date().toISOString().replace(/[:.]/g, "-");
      const cycleLogFile = path.join(CYCLES_DIR, `cycle-${String(cycleIndex).padStart(4, "0")}-${cycleStamp}.log`);
      await fs.writeFile(CURRENT_CYCLE_STATUS_FILE, "", "utf8");
      await updateRunnerStatus({
        state: "running",
        cycleCount: cycleIndex,
        lastBranchSweep: branchSweep.summary ?? null,
        currentLogFile: relativePath(cycleLogFile),
        nextRunAt: null,
        blockReason: null,
        blockDetails: null,
      });
      await logRunner(`cycle ${cycleIndex} starting -> ${relativePath(cycleLogFile)}`);

      const result = await runBoundedCycle(cycleIndex, cycleLogFile);
      const cycleStatus = await readJsonIfPresent(CURRENT_CYCLE_STATUS_FILE);
      const dirtyRecovery = await tryAutoSnapshotDirtyCycle();
      await logRunner(
        `cycle ${cycleIndex} finished code=${result.exitCode ?? "null"} signal=${result.signal ?? "none"} outcome=${cycleStatus?.outcome ?? "unknown"} recovery=${dirtyRecovery?.recovered ? dirtyRecovery.branch : "none"}`,
      );

      await updateRunnerStatus({
        state: shutdownRequest ? "stopping" : "sleeping",
        currentLogFile: relativePath(cycleLogFile),
        lastCycle: {
          index: cycleIndex,
          startedAt: result.startedAt,
          endedAt: result.endedAt,
          exitCode: result.exitCode,
          signal: result.signal,
          logFile: relativePath(cycleLogFile),
          phase: cycleStatus?.phase ?? null,
          outcome: cycleStatus?.outcome ?? null,
          message: cycleStatus?.message ?? null,
        },
        recovery: dirtyRecovery
          ? {
              recovered: dirtyRecovery.recovered,
              branch: dirtyRecovery.branch ?? null,
              commit: dirtyRecovery.commit ?? null,
              reason: dirtyRecovery.reason ?? null,
              paths: dirtyRecovery.paths ?? [],
            }
          : null,
        nextRunAt: shutdownRequest ? null : futureIso(LOOP_INTERVAL_SECONDS),
      });

      const commit = (() => { try { return execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8', cwd: ROOT }).trim(); } catch { return null; } })();
      const durationMs = result.startedAt && result.endedAt
        ? new Date(result.endedAt).getTime() - new Date(result.startedAt).getTime()
        : null;
      const metricsLine = JSON.stringify({
        timestamp: result.endedAt ?? new Date().toISOString(),
        cycleCount: cycleIndex,
        exitCode: result.exitCode ?? null,
        durationMs,
        commit,
      }) + "\n";
      await fs.appendFile(path.join(ROOT, "reports", "autoloop-metrics.ndjson"), metricsLine, "utf8").catch(() => {});

      if (await syncStopFileState()) break;
      if (await sleepWithStopPolling(LOOP_INTERVAL_SECONDS)) break;
    }
  } catch (err) {
    fatalError = err;
    const message = err instanceof Error ? err.stack || err.message : String(err);
    await updateRunnerStatus({
      state: "error",
      nextRunAt: null,
      error: message,
      finishedAt: new Date().toISOString(),
    }).catch(() => {});
    await logRunner(`fatal error: ${message}`).catch(() => {});
    console.error(message);
    process.exitCode = 1;
  } finally {
    stopStatusHeartbeat();
    try {
      if (!fatalError) {
        const shutdown = shutdownRequest || {
          reason: "completed",
          requestedAt: new Date().toISOString(),
        };
        await updateRunnerStatus({
          state: "stopped",
          nextRunAt: null,
          shutdown,
          finishedAt: new Date().toISOString(),
        });
        await logRunner(`stopped (${shutdown.reason})`);
      }
    } finally {
      const released = await releaseRunnerPidFile({
        filePath: PID_FILE,
        pid: process.pid,
        token: runnerOwnership.token,
      });
      runnerOwnership = null;
      if (!released) throw new Error("Autoloop runner ownership changed before release.");
    }
  }
}

function clampInt(raw, fallback, min, max) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(n)));
}

function relativePath(target) {
  return path.relative(ROOT, target) || ".";
}

function futureIso(seconds) {
  return new Date(Date.now() + seconds * 1000).toISOString();
}

async function ensureStateDir() {
  await fs.mkdir(CYCLES_DIR, { recursive: true });
}

async function clearLaunchArtifacts() {
  await safeUnlink(STOP_FILE);
}

async function updateRunnerStatus(patch) {
  runnerState = {
    ...runnerState,
    ...patch,
    updatedAt: new Date().toISOString(),
  };
  await writeJsonFileAtomic(STATUS_FILE, runnerState);
  await writeJsonFileAtomic(REPO_STATUS_FILE, runnerState);
}

function startStatusHeartbeat() {
  stopStatusHeartbeat();
  statusHeartbeatTimer = setInterval(() => {
    void updateRunnerStatus({ heartbeatAt: new Date().toISOString(), pid: process.pid });
  }, STATUS_HEARTBEAT_SECONDS * 1000);
  statusHeartbeatTimer.unref?.();
}

function stopStatusHeartbeat() {
  if (!statusHeartbeatTimer) return;
  clearInterval(statusHeartbeatTimer);
  statusHeartbeatTimer = null;
}

async function logRunner(message) {
  const line = `[${new Date().toISOString()}] ${message}\n`;
  await fs.appendFile(RUNNER_LOG_FILE, line, "utf8");
}

async function detectPreflightBlock() {
  const recoveryBlock = await readJsonIfPresent(RECOVERY_BLOCK_FILE);
  if (recoveryBlock) {
    return {
      reason: "a failed autoloop cycle was saved to a recovery branch; operator review is required before more bounded cycles run",
      details: [
        `recovery branch: ${recoveryBlock.branch ?? "unknown"}`,
        `recovery commit: ${recoveryBlock.commit ?? "unknown"}`,
        `clear ${relativePath(RECOVERY_BLOCK_FILE)} only after reviewing or merging the recovery patch`,
      ],
    };
  }

  let diskShortage = null;
  try {
    const volume = await fs.statfs(ROOT);
    diskShortage = describeDiskReserveShortage({
      availableBytes: Number(volume.bavail) * Number(volume.bsize),
      minFreeMb: process.env.AUTOLOOP_MIN_FREE_MB ?? 3072,
    });
  } catch {
    // A volume that cannot be measured is not treated as full.
  }
  if (diskShortage) {
    return { reason: diskShortage, details: [] };
  }

  const requestedBackend = String(process.env.AUTOLOOP_BACKEND || "auto").trim().toLowerCase();
  const hasAnthropicKey = Boolean(process.env.ANTHROPIC_API_KEY);
  const hasOpenAiKey = Boolean(process.env.OPENAI_API_KEY);
  const hasCodex = commandExists("codex");
  const backendAvailable =
    requestedBackend === "anthropic" || requestedBackend === "claude"
      ? hasAnthropicKey
      : requestedBackend === "openai" || requestedBackend === "responses"
        ? hasOpenAiKey
        : requestedBackend === "codex"
          ? hasCodex
          : hasAnthropicKey || hasOpenAiKey || hasCodex;

  if (!backendAvailable) {
    return {
      reason:
        requestedBackend && requestedBackend !== "auto"
          ? `requested autoloop backend \"${requestedBackend}\" is unavailable; waiting before the next bounded cycle`
          : "none of ANTHROPIC_API_KEY, OPENAI_API_KEY, or Codex CLI is available; waiting before the next bounded cycle",
      details: [],
    };
  }

  let status = runCommand("git", ["status", "--porcelain"], { trimOutput: false });
  if (!status) return null;

  const dirtyRecovery = await tryAutoSnapshotDirtyCycle();
  status = runCommand("git", ["status", "--porcelain"], { trimOutput: false });
  if (!status) return null;

  const dirtyCheckpoint = await tryAutoCheckpointDirtyWorktree();
  status = runCommand("git", ["status", "--porcelain"], { trimOutput: false });
  if (status) {
    return {
      reason:
        dirtyCheckpoint && dirtyCheckpoint.recovered
          ? "dirty worktree persisted after auto-checkpoint recovery; waiting for operator cleanup before bounded autoloop runs"
          : dirtyRecovery && dirtyRecovery.recovered
            ? "dirty worktree persisted after auto-snapshot recovery; waiting for operator cleanup before bounded autoloop runs"
            : "dirty worktree; waiting for operator cleanup before bounded autoloop runs",
      details: status.split(/\r?\n/).filter(Boolean).slice(0, 40),
    };
  }

  return null;
}

function splitNonEmptyLines(raw) {
  return String(raw ?? "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

function listUnmergedConflictPaths() {
  return uniqueStrings(runCommand("git", ["diff", "--name-only", "--diff-filter=U"], { trimOutput: false }).split(/\r?\n/))
    .map((line) => line.trim())
    .filter(Boolean);
}

function buildMergeCommitMessage(shortName = "", branchRef = "") {
  if (shortName === BASE_BRANCH || branchRef === `origin/${BASE_BRANCH}`) {
    return `autoloop: sync ${BASE_BRANCH} with origin/${BASE_BRANCH}`;
  }
  return `autoloop: merge ${shortName || branchRef} into ${BASE_BRANCH}`;
}

function mergeChangedHaskellFiles(fromRef, toRef = "HEAD") {
  const changed = splitNonEmptyLines(
    runCommand("git", ["diff", "--name-only", `${fromRef}..${toRef}`], { trimOutput: false }),
  );
  return changed.some((file) => file.startsWith("haskell/") && file.endsWith(".hs"));
}

// Compile the reconciled base branch. Returns { ok, skipped, error }. Reuses the
// same ghcup bootstrapping as the verification commands so the toolchain env
// matches CI. Never throws — a thrown error is reported as a failed gate.
function runMergeBuildGate() {
  if (!MERGE_BUILD_GATE_ENABLED) return { ok: true, skipped: "disabled", error: null };
  const command = prepareShellCommand("cd haskell && cabal build all");
  try {
    runCommand("bash", ["-lc", command], { capture: true });
    return { ok: true, skipped: null, error: null };
  } catch (err) {
    return { ok: false, skipped: null, error: String(err?.message ?? err).slice(0, 4000) };
  }
}

function mergeCanonicalVerificationTarget(fromRef, toRef = "HEAD") {
  const changedPaths = splitNonEmptyLines(
    runCommand("git", ["diff", "--name-only", `${fromRef}..${toRef}`], { trimOutput: false }),
  );
  return selectMergeVerificationTarget(changedPaths);
}

function runMergeCanonicalVerificationGate(fromRef, toRef = "HEAD") {
  let target = null;
  let command = `git diff --name-only ${fromRef}..${toRef}`;
  try {
    target = mergeCanonicalVerificationTarget(fromRef, toRef);
    if (!target) return { ok: true, target: null, command: null };
    command = `bash scripts/verify.sh ${target}`;
    runCommand("bash", ["scripts/verify.sh", target], { capture: false });
    return { ok: true, target, command };
  } catch (err) {
    return {
      ok: false,
      target,
      command,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

function mergeRefOntoBaseBranch(branchRef, shortName = normalizeGitBranchShortName(branchRef)) {
  const headBefore = runCommand("git", ["rev-parse", "HEAD"]);
  const mergeMessage = buildMergeCommitMessage(shortName, branchRef);
  const mergeArgs = ["merge", "--no-ff", "-m", mergeMessage, branchRef];

  try {
    runCommand("git", mergeArgs, { capture: false });
  } catch (err) {
    const conflicts = listUnmergedConflictPaths();
    if (conflicts.length === 0) throw err;

    // NEVER auto-resolve conflicts. The previous policy (git restore
    // --source=HEAD on conflicted paths) kept the base side of conflicted
    // files while cleanly-merged files kept the branch side — a semantically
    // torn tree that broke main twice (PR #147, PR #150) and silently
    // dropped tested functionality. Conflicts mean two histories disagree
    // about the same code; that judgement belongs to a human. Abort, leave
    // the branch unmerged, and flag it for operator review.
    runCommand("git", ["merge", "--abort"], { capture: false });

    return {
      outcome: "conflict-aborted",
      ref: branchRef,
      shortName,
      headBefore,
      headAfter: runCommand("git", ["rev-parse", "HEAD"]),
      conflicts,
    };
  }

  const headAfter = runCommand("git", ["rev-parse", "HEAD"]);
  return {
    outcome: headAfter === headBefore ? "noop" : "merged",
    ref: branchRef,
    shortName,
    headBefore,
    headAfter,
    conflicts: [],
  };
}

function rebaseBaseBranchOntoOrigin() {
  const remoteRef = `origin/${BASE_BRANCH}`;
  const headBefore = runCommand("git", ["rev-parse", "HEAD"]);
  const remoteHead = runCommand("git", ["rev-parse", remoteRef]);
  if (headBefore === remoteHead) {
    return {
      outcome: "noop",
      ref: remoteRef,
      shortName: BASE_BRANCH,
      headBefore,
      headAfter: headBefore,
      conflicts: [],
    };
  }

  try {
    runCommand("git", ["rebase", remoteRef], { capture: false });
  } catch {
    try {
      runCommand("git", ["rebase", "--abort"], { capture: false });
    } catch {}
    return mergeRefOntoBaseBranch(remoteRef, BASE_BRANCH);
  }

  return {
    outcome: "rebased",
    ref: remoteRef,
    shortName: BASE_BRANCH,
    headBefore,
    headAfter: runCommand("git", ["rev-parse", "HEAD"]),
    conflicts: [],
  };
}

function syncBaseBranchToOrigin() {
  return rebaseBaseBranchOntoOrigin();
}

function pushBaseBranchWithRetry() {
  try {
    runCommand("git", ["push", "origin", `${BASE_BRANCH}:refs/heads/${BASE_BRANCH}`], { capture: false });
    return { pushed: true, retried: false, retrySync: null };
  } catch {
    runCommand("git", ["fetch", "origin", "--prune"], { capture: false });
    const retrySync = syncBaseBranchToOrigin();
    if (retrySync.outcome === "conflict-aborted") {
      // The push raced a remote update that conflicts with the local base.
      // Resolution is disabled, so keep the work local and unpushed; the
      // next reconcile cycle halts on the same conflict for an operator.
      return { pushed: false, retried: true, retrySync };
    }
    runCommand("git", ["push", "origin", `${BASE_BRANCH}:refs/heads/${BASE_BRANCH}`], { capture: false });
    return { pushed: true, retried: true, retrySync };
  }
}

function isIgnorablePruneError(message) {
  const text = String(message ?? "");
  return (
    /remote ref does not exist/i.test(text) ||
    /remote ref not found/i.test(text) ||
    /unable to delete .*remote ref does not exist/i.test(text) ||
    /branch .* not found/i.test(text)
  );
}

function listWorktreeBranches() {
  const lines = splitNonEmptyLines(runCommand("git", ["worktree", "list", "--porcelain"], { trimOutput: false }));
  const branches = new Set();
  for (const line of lines) {
    if (!line.startsWith("branch ")) continue;
    const shortName = normalizeGitBranchShortName(line.slice("branch ".length).trim());
    if (shortName) branches.add(shortName);
  }
  return branches;
}

function pruneMergedRefsOnBaseBranch(baseBranch) {
  runCommand("git", ["worktree", "prune"], { capture: false });
  const localBranches = splitNonEmptyLines(
    runCommand("git", ["branch", "--format=%(refname:short)", "--merged", baseBranch], { trimOutput: false }),
  );
  const remoteBranches = splitNonEmptyLines(
    runCommand("git", ["branch", "-r", "--format=%(refname:short)", "--merged", baseBranch], { trimOutput: false }),
  );
  const candidates = buildBranchMergeCandidates({
    localBranches,
    remoteBranches,
    baseBranch,
  });
  // Recovery/checkpoint refs preserve failed or operator-owned work. They are
  // eligible for cleanup only after Git itself reports them merged into the
  // base branch; never prune them merely because they use an autoloop prefix.
  const scratchCandidates = buildAutoloopScratchBranchCandidates({
    localBranches,
    remoteBranches,
    baseBranch,
  });
  const candidatesByShortName = new Map();
  for (const candidate of [...candidates, ...scratchCandidates]) {
    if (!candidate?.shortName || candidatesByShortName.has(candidate.shortName)) continue;
    candidatesByShortName.set(candidate.shortName, candidate);
  }
  const combinedCandidates = Array.from(candidatesByShortName.values()).sort((left, right) =>
    left.shortName.localeCompare(right.shortName),
  );
  const worktreeBranches = listWorktreeBranches();
  const prunedLocalBranches = [];
  const prunedRemoteBranches = [];
  const skippedWorktreeBranches = [];
  const pruneErrors = [];

  for (const candidate of combinedCandidates) {
    if (candidate.remoteRef) {
      try {
        runCommand("git", ["push", "origin", "--delete", candidate.shortName], { capture: false });
        prunedRemoteBranches.push(candidate.shortName);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (!isIgnorablePruneError(message)) {
          pruneErrors.push({ branch: candidate.shortName, scope: "remote", error: message });
        }
      }
    }

    if (candidate.localRef) {
      if (worktreeBranches.has(candidate.shortName)) {
        skippedWorktreeBranches.push(candidate.shortName);
        continue;
      }
      try {
        runCommand("git", ["branch", "-D", candidate.shortName], { capture: false });
        prunedLocalBranches.push(candidate.shortName);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (!isIgnorablePruneError(message)) {
          pruneErrors.push({ branch: candidate.shortName, scope: "local", error: message });
        }
      }
    }
  }

  if (prunedRemoteBranches.length > 0) {
    runCommand("git", ["fetch", "origin", "--prune"], { capture: false });
  }

  return {
    candidateBranches: combinedCandidates.map((candidate) => candidate.shortName),
    scratchCandidateBranches: scratchCandidates.map((candidate) => candidate.shortName),
    prunedLocalBranches,
    prunedRemoteBranches,
    skippedWorktreeBranches,
    pruneErrors,
  };
}

async function reconcileUnmergedBranchesOntoBaseBranch() {
  const startedAt = new Date().toISOString();

  try {
    runCommand("git", ["fetch", "origin", "--prune"], { capture: false });
    const currentBranch = normalizeGitBranchShortName(runCommand("git", ["branch", "--show-current"])) || BASE_BRANCH;
    if (currentBranch !== BASE_BRANCH) {
      runCommand("git", ["checkout", BASE_BRANCH], { capture: false });
    }

    const originSync = syncBaseBranchToOrigin();
    if (originSync.outcome === "conflict-aborted") {
      // The local base branch and origin disagree in ways git cannot merge
      // cleanly. Nothing should be merged or pushed on top of a base in this
      // state; block the loop and wait for an operator.
      await logRunner(
        `branch reconciliation halted: syncing ${BASE_BRANCH} with origin conflicts in ${originSync.conflicts.length} file(s); operator must resolve`,
      );
      return {
        ok: false,
        reason: `${BASE_BRANCH} conflicts with origin/${BASE_BRANCH}; automated resolution is disabled, operator must reconcile`,
        details: originSync.conflicts.slice(0, 40),
        summary: {
          startedAt,
          endedAt: new Date().toISOString(),
          baseBranch: BASE_BRANCH,
          syncedOrigin: "conflict-aborted",
          conflictedFiles: originSync.conflicts,
          pushed: false,
          head: runCommand("git", ["rev-parse", "HEAD"]),
        },
      };
    }
    const baseHeadAfterSync = runCommand("git", ["rev-parse", "HEAD"]);
    const localBranches = splitNonEmptyLines(
      runCommand("git", ["branch", "--format=%(refname:short)", "--no-merged", BASE_BRANCH], { trimOutput: false }),
    );
    const remoteBranches = splitNonEmptyLines(
      runCommand("git", ["branch", "-r", "--format=%(refname:short)", "--no-merged", BASE_BRANCH], { trimOutput: false }),
    );
    const candidates = buildBranchMergeCandidates({
      localBranches,
      remoteBranches,
      baseBranch: BASE_BRANCH,
    }).filter((candidate) => isAutoloopMergeBranch(candidate.shortName));

    const mergedBranches = [];
    const conflictAbortedBranches = [];

    for (const candidate of candidates) {
      const mergeResult = mergeRefOntoBaseBranch(candidate.ref, candidate.shortName);
      if (mergeResult.outcome === "merged") {
        mergedBranches.push(candidate.shortName);
        continue;
      }
      if (mergeResult.outcome === "conflict-aborted") {
        conflictAbortedBranches.push({
          branch: candidate.shortName,
          conflicts: mergeResult.conflicts,
        });
      }
    }

    // Build gate: before pushing any newly merged work, confirm the reconciled
    // tree still compiles. Even a clean merge can be a semantic break (callers
    // in one file without their definitions in another), which must never
    // reach origin/<base>. On failure, roll the whole batch back to the
    // origin-synced head and skip the push so the offending branches stay
    // unmerged for the next cycle / human review.
    const haskellMergeChanged = mergedBranches.length > 0 && mergeChangedHaskellFiles(baseHeadAfterSync);
    if (haskellMergeChanged) {
      const buildGate = runMergeBuildGate();
      if (!buildGate.ok) {
        runCommand("git", ["reset", "--hard", baseHeadAfterSync], { capture: false });
        const rolledBack = [...mergedBranches];
        await logRunner(
          `branch reconciliation rolled back ${rolledBack.length} merge(s) into ${BASE_BRANCH}: build gate failed`,
        );
        return {
          ok: false,
          reason: `merge build gate failed; rolled back ${rolledBack.length} branch merge(s) to keep ${BASE_BRANCH} building`,
          details: [...rolledBack.map((branch) => `rolled-back:${branch}`), buildGate.error].filter(Boolean).slice(0, 40),
          summary: {
            startedAt,
            endedAt: new Date().toISOString(),
            baseBranch: BASE_BRANCH,
            syncedOrigin: originSync.outcome,
            candidateBranches: candidates.map((candidate) => candidate.shortName),
            mergedBranches: [],
            conflictAbortedBranches,
            rolledBackBranches: rolledBack,
            buildGate: "failed",
            pushed: false,
            head: runCommand("git", ["rev-parse", "HEAD"]),
          },
        };
      }
    }

    const canonicalVerification =
      mergedBranches.length > 0
        ? runMergeCanonicalVerificationGate(baseHeadAfterSync)
        : { ok: true, target: null, command: null };
    if (!canonicalVerification.ok) {
      runCommand("git", ["reset", "--hard", baseHeadAfterSync], { capture: false });
      const rolledBack = [...mergedBranches];
      await logRunner(
        `branch reconciliation rolled back ${rolledBack.length} merge(s) into ${BASE_BRANCH}: ${canonicalVerification.command} failed`,
      );
      return {
        ok: false,
        reason: `canonical merge verification failed; rolled back ${rolledBack.length} branch merge(s) to keep ${BASE_BRANCH} verified`,
        details: [...rolledBack.map((branch) => `rolled-back:${branch}`), canonicalVerification.error]
          .filter(Boolean)
          .slice(0, 40),
        summary: {
          startedAt,
          endedAt: new Date().toISOString(),
          baseBranch: BASE_BRANCH,
          syncedOrigin: originSync.outcome,
          candidateBranches: candidates.map((candidate) => candidate.shortName),
          mergedBranches: [],
          conflictAbortedBranches,
          rolledBackBranches: rolledBack,
          buildGate: haskellMergeChanged ? "passed" : "not-required",
          canonicalVerification: canonicalVerification.command,
          canonicalVerificationOutcome: "failed",
          pushed: false,
          head: runCommand("git", ["rev-parse", "HEAD"]),
        },
      };
    }

    const shouldPush = originSync.outcome !== "noop" || mergedBranches.length > 0;
    const pushResult = shouldPush ? pushBaseBranchWithRetry() : { pushed: false, retried: false, retrySync: null };
    if (pushResult.retrySync?.outcome === "conflict-aborted") {
      // The base now carries unpushed merges and conflicts with origin.
      // Nothing else may run this cycle — in particular not the ref prune
      // below, which would see those merges as --merged into the local base
      // and delete the only branch refs for work that never reached
      // origin/<base>. Surface the same operator block as the sync-time
      // conflict guard.
      await logRunner(
        `branch reconciliation could not push ${BASE_BRANCH}: origin moved with conflicting changes; operator must reconcile`,
      );
      return {
        ok: false,
        reason: `${BASE_BRANCH} conflicts with origin/${BASE_BRANCH} after a push retry; automated resolution is disabled, operator must reconcile`,
        details: pushResult.retrySync.conflicts.slice(0, 40),
        summary: {
          startedAt,
          endedAt: new Date().toISOString(),
          baseBranch: BASE_BRANCH,
          syncedOrigin: originSync.outcome,
          candidateBranches: candidates.map((candidate) => candidate.shortName),
          mergedBranches,
          conflictAbortedBranches,
          pushed: false,
          pushRetried: true,
          retrySyncOutcome: "conflict-aborted",
          conflictedFiles: pushResult.retrySync.conflicts,
          head: runCommand("git", ["rev-parse", "HEAD"]),
        },
      };
    }
    const pruneResult = pruneMergedRefsOnBaseBranch(BASE_BRANCH);
    const summary = {
      startedAt,
      endedAt: new Date().toISOString(),
      baseBranch: BASE_BRANCH,
      syncedOrigin: originSync.outcome,
      candidateBranches: candidates.map((candidate) => candidate.shortName),
      mergedBranches,
      conflictAbortedBranches,
      pushed: pushResult.pushed,
      pushRetried: pushResult.retried,
      retrySyncOutcome: pushResult.retrySync?.outcome ?? null,
      canonicalVerification: canonicalVerification.command,
      canonicalVerificationOutcome: canonicalVerification.command ? "passed" : "not-required",
      buildGate: haskellMergeChanged ? "passed" : "not-required",
      pruneCandidateBranches: pruneResult.candidateBranches,
      scratchCandidateBranches: pruneResult.scratchCandidateBranches,
      prunedLocalBranches: pruneResult.prunedLocalBranches,
      prunedRemoteBranches: pruneResult.prunedRemoteBranches,
      skippedWorktreeBranches: pruneResult.skippedWorktreeBranches,
      pruneErrors: pruneResult.pruneErrors,
      head: runCommand("git", ["rev-parse", "HEAD"]),
    };

    if (pruneResult.pruneErrors.length > 0) {
      return {
        ok: false,
        reason: `merged ref pruning on ${BASE_BRANCH} failed`,
        details: pruneResult.pruneErrors.map((item) => `${item.scope}:${item.branch}: ${item.error}`).slice(0, 40),
        summary,
      };
    }

    if (mergedBranches.length > 0) {
      await logRunner(`branch reconciliation merged ${mergedBranches.length} branch(es) into ${BASE_BRANCH}`);
    }
    if (conflictAbortedBranches.length > 0) {
      const flagged = conflictAbortedBranches
        .map((item) => `${item.branch} (${item.conflicts.slice(0, 5).join(", ")})`)
        .join("; ");
      await logRunner(
        `branch reconciliation left ${conflictAbortedBranches.length} branch(es) unmerged due to conflicts — operator review required: ${flagged}`,
      );
    }
    if (pruneResult.prunedLocalBranches.length > 0 || pruneResult.prunedRemoteBranches.length > 0) {
      await logRunner(
        `branch reconciliation pruned ${pruneResult.prunedLocalBranches.length} local and ${pruneResult.prunedRemoteBranches.length} remote merged ref(s)`,
      );
    } else if (pruneResult.skippedWorktreeBranches.length > 0) {
      await logRunner(
        `branch reconciliation skipped ${pruneResult.skippedWorktreeBranches.length} merged local ref(s) still attached to worktrees`,
      );
    } else if (originSync.outcome !== "noop" && pushResult.pushed) {
      await logRunner(`branch reconciliation refreshed ${BASE_BRANCH} from origin/${BASE_BRANCH}`);
    }

    return { ok: true, summary };
  } catch (err) {
    try {
      runCommand("git", ["merge", "--abort"], { capture: false });
    } catch {}

    const message = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      reason: `branch reconciliation onto ${BASE_BRANCH} failed`,
      details: splitNonEmptyLines(message).slice(0, 40),
      summary: {
        startedAt,
        endedAt: new Date().toISOString(),
        baseBranch: BASE_BRANCH,
        error: message,
      },
    };
  }
}

function runCommand(command, args, opts = {}) {
  const capture = opts.capture !== false;
  const trimOutput = opts.trimOutput !== false;
  try {
    const out = execFileSync(command, args, {
      cwd: ROOT,
      encoding: "utf8",
      stdio: capture ? ["ignore", "pipe", "pipe"] : "inherit",
    });
    return capture ? (trimOutput ? out.trim() : out) : "";
  } catch (err) {
    const stdout = err?.stdout ? String(err.stdout) : "";
    const stderr = err?.stderr ? String(err.stderr) : "";
    throw new Error(`${command} ${args.join(" ")} failed.\n${stdout}${stderr}`.trim());
  }
}

function sanitizeRecoveryBranchPart(raw, fallback = "snapshot") {
  const normalized = String(raw ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._/-]+/g, "-")
    .replace(/\/+/g, "/")
    .replace(/^-+|-+$/g, "")
    .replace(/\/$/g, "");
  const flattened = normalized.replace(/\//g, "-");
  return flattened || fallback;
}

function buildDirtyRecoveryBranchName(kind, rawLabel = "") {
  const branchKind = kind === "checkpoint" ? "checkpoint" : "recovery";
  const basePart = sanitizeRecoveryBranchPart(BASE_BRANCH, "main");
  const labelPart = sanitizeRecoveryBranchPart(rawLabel, branchKind);
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").toLowerCase();
  return `autoloop/${branchKind}/${basePart}/${labelPart}-${stamp}`;
}

function pushHeadToRecoveryBranch(branchName) {
  runCommand("git", ["push", "-u", "origin", `HEAD:refs/heads/${branchName}`], { capture: false });
  return { pushed: true };
}

function restoreBaseBranchAfterRecovery(recoveryBranch) {
  runCommand("git", ["fetch", "origin", "--prune"], { capture: false });
  runCommand("git", ["checkout", BASE_BRANCH], { capture: false });
  const baseSync = syncBaseBranchToOrigin();
  if (recoveryBranch && isAutoloopRecoveryBranch(recoveryBranch)) {
    try {
      runCommand("git", ["branch", "-D", recoveryBranch], { capture: false });
    } catch {}
  }
  return baseSync;
}

async function tryAutoSnapshotDirtyCycle() {
  const dirtyStatus = runCommand("git", ["status", "--porcelain"], { trimOutput: false });
  const dirtyPaths = parseGitStatusPaths(dirtyStatus);
  if (dirtyPaths.length === 0) return null;

  const cycleStatus = await readJsonIfPresent(CURRENT_CYCLE_STATUS_FILE);
  const changedPaths = Array.isArray(cycleStatus?.changedPaths)
    ? cycleStatus.changedPaths.map((value) => String(value))
    : [];
  if (cycleStatus?.phase !== "error" || changedPaths.length === 0) {
    return {
      recovered: false,
      reason: "dirty worktree is not a recoverable failed autoloop cycle",
      paths: dirtyPaths,
    };
  }

  const expected = new Set(changedPaths);
  const exactlyMatchesFailedCycle =
    dirtyPaths.length === expected.size && dirtyPaths.every((item) => expected.has(item));
  if (!exactlyMatchesFailedCycle) {
    return {
      recovered: false,
      reason: "dirty worktree does not exactly match the last failed cycle changedPaths",
      paths: dirtyPaths,
    };
  }

  const commitMessage = `WIP: save failed autoloop cycle ${cycleStatus?.runId || "cycle"}`;
  const recoveryBranch = buildDirtyRecoveryBranchName("recovery", cycleStatus?.runId || "cycle");

  try {
    runCommand("git", ["config", "user.name", "autoloop[bot]"], { capture: false });
    runCommand("git", ["config", "user.email", "autoloop[bot]@users.noreply.github.com"], { capture: false });
    runCommand("git", ["checkout", "-b", recoveryBranch], { capture: false });
    runCommand("git", ["add", "--", ...dirtyPaths], { capture: false });
    runCommand("git", ["commit", "-m", commitMessage], { capture: false });
    const commit = runCommand("git", ["rev-parse", "HEAD"]);
    const pushResult = pushHeadToRecoveryBranch(recoveryBranch);
    const baseSync = restoreBaseBranchAfterRecovery(recoveryBranch);
    await writeJsonFileAtomic(CURRENT_CYCLE_STATUS_FILE, {
      ...(cycleStatus || {}),
      recoveryBranch,
      recoveryMode: "recovery-branch",
      recoveryCommit: commit,
      recoveredDirtyPaths: dirtyPaths,
      recoveredAt: new Date().toISOString(),
      recoveryPushed: pushResult.pushed,
      recoveryBaseSync: baseSync,
    });
    await writeJsonFileAtomic(RECOVERY_BLOCK_FILE, {
      branch: recoveryBranch,
      commit,
      paths: dirtyPaths,
      createdAt: new Date().toISOString(),
    });
    await logRunner(`auto-committed failed dirty cycle to ${recoveryBranch} (${commit}) and restored ${BASE_BRANCH}`);
    return {
      recovered: true,
      branch: recoveryBranch,
      commit,
      pushed: pushResult.pushed,
      baseSync,
      paths: dirtyPaths,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    await logRunner(`auto-snapshot recovery failed: ${message}`);
    return {
      recovered: false,
      reason: message,
      paths: dirtyPaths,
    };
  }
}

function analyzeDirtyWorktree(paths, currentBranch) {
  const segments = paths
    .map((item) => String(item).split("/")[0] || String(item))
    .filter(Boolean);
  const topScopes = Array.from(new Set(segments)).slice(0, 4);
  const scopeSummary = topScopes.length > 0 ? topScopes.join(", ") : "misc";
  return {
    commitMessage: "chore(autoloop): checkpoint dirty worktree",
    summary: `Checkpoint dirty worktree from ${currentBranch || "main"} covering ${scopeSummary}.`,
  };
}

async function tryAutoCheckpointDirtyWorktree() {
  const dirtyStatus = runCommand("git", ["status", "--porcelain"], { trimOutput: false });
  const dirtyPaths = parseGitStatusPaths(dirtyStatus);
  if (dirtyPaths.length === 0) return null;

  const currentBranch = runCommand("git", ["branch", "--show-current"]) || BASE_BRANCH;
  const checkpointBranch = buildDirtyRecoveryBranchName("checkpoint", currentBranch || BASE_BRANCH);
  const analysis = analyzeDirtyWorktree(dirtyPaths, currentBranch);
  const commitBody = [
    analysis.summary,
    "",
    "Dirty worktree analysis:",
    `- source branch: ${currentBranch}`,
    `- paths: ${dirtyPaths.join(", ")}`,
  ].join("\n");
  try {
    runCommand("git", ["config", "user.name", "autoloop[bot]"], { capture: false });
    runCommand("git", ["config", "user.email", "autoloop[bot]@users.noreply.github.com"], { capture: false });
    runCommand("git", ["stash", "push", "-m", "autoloop dirty stash"], { capture: false });
    runCommand("git", ["checkout", "-b", checkpointBranch], { capture: false });
    runCommand("git", ["stash", "pop"], { capture: false });
    runCommand("git", ["add", "-A"], { capture: false });
    runCommand("git", ["commit", "-m", analysis.commitMessage, "-m", commitBody], { capture: false });
    const commit = runCommand("git", ["rev-parse", "HEAD"]);
    const pushResult = pushHeadToRecoveryBranch(checkpointBranch);
    const baseSync = restoreBaseBranchAfterRecovery(checkpointBranch);
    await logRunner(`auto-committed dirty worktree to ${checkpointBranch} (${commit}) and restored ${BASE_BRANCH}`);
    return {
      recovered: true,
      branch: checkpointBranch,
      commit,
      pushed: pushResult.pushed,
      baseSync,
      paths: dirtyPaths,
      commitMessage: analysis.commitMessage,
      reason: analysis.summary,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    await logRunner(`auto-checkpoint failed: ${message}`);
    return {
      recovered: false,
      reason: message,
      paths: dirtyPaths,
      commitMessage: analysis.commitMessage,
    };
  }
}

function commandExists(command) {
  try {
    execFileSync("/bin/bash", ["-lc", `command -v ${JSON.stringify(command)} >/dev/null`], {
      cwd: ROOT,
      stdio: ["ignore", "ignore", "ignore"],
    });
    return true;
  } catch {
    return false;
  }
}

async function runBoundedCycle(cycleIndex, cycleLogFile) {
  const startedAt = new Date().toISOString();
  const logStream = createWriteStream(cycleLogFile, { flags: "a" });
  logStream.write(`[${startedAt}] cycle ${cycleIndex} starting\n`);

  return await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["scripts/autoloop.mjs", ...CHILD_ARGS], {
      cwd: ROOT,
      env: {
        ...process.env,
        AUTOLOOP_RUN_MODE: "bounded",
        AUTOLOOP_RUN_ID: `cycle-${cycleIndex}`,
        AUTOLOOP_STATUS_FILE: CURRENT_CYCLE_STATUS_FILE,
      },
      stdio: ["ignore", "pipe", "pipe"],
    });

    activeChild = { child, cycleIndex };

    const stopTimer = setInterval(() => {
      void syncStopFileState();
    }, STOP_POLL_SECONDS * 1000);

    child.stdout.on("data", (chunk) => {
      logStream.write(chunk);
    });
    child.stderr.on("data", (chunk) => {
      logStream.write(chunk);
    });
    child.on("error", (err) => {
      clearInterval(stopTimer);
      activeChild = null;
      logStream.end();
      reject(err);
    });
    child.on("close", (exitCode, signal) => {
      clearInterval(stopTimer);
      activeChild = null;
      const endedAt = new Date().toISOString();
      logStream.write(`[${endedAt}] cycle ${cycleIndex} finished code=${exitCode ?? "null"} signal=${signal ?? "none"}\n`);
      logStream.end();
      resolve({ startedAt, endedAt, exitCode, signal });
    });
  });
}

async function readJsonIfPresent(filePath) {
  const raw = await fs.readFile(filePath, "utf8").catch(() => "");
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    return null;
  }
}

async function stopFileExists() {
  try {
    await fs.access(STOP_FILE);
    return true;
  } catch {
    return false;
  }
}

async function syncStopFileState() {
  if (!(await stopFileExists())) return Boolean(shutdownRequest);
  requestShutdown("stop file requested by operator");
  return true;
}

function requestShutdown(reason, signalName = "SIGTERM") {
  if (shutdownRequest) return;
  shutdownRequest = {
    reason,
    signal: signalName,
    requestedAt: new Date().toISOString(),
  };
  void fs.writeFile(STOP_FILE, `${shutdownRequest.requestedAt} ${reason}\n`, "utf8");
  void updateRunnerStatus({ state: "stopping", shutdown: shutdownRequest, nextRunAt: null });
  void logRunner(`shutdown requested (${reason})`);

  if (!activeChild) return;
  activeChild.child.kill(signalName);
  setTimeout(() => {
    if (!activeChild) return;
    activeChild.child.kill("SIGKILL");
  }, 30000).unref();
}

function installSignalHandlers() {
  process.on("SIGINT", () => {
    requestShutdown("received SIGINT", "SIGINT");
  });
  process.on("SIGTERM", () => {
    requestShutdown("received SIGTERM", "SIGTERM");
  });
}

async function sleepWithStopPolling(seconds) {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    if (await syncStopFileState()) return true;
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) break;
    await wait(Math.min(remainingMs, STOP_POLL_SECONDS * 1000));
  }
  return await syncStopFileState();
}

function wait(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

async function safeUnlink(filePath) {
  await fs.unlink(filePath).catch(() => {});
}

async function readTextIfPresent(filePath) {
  try {
    return await fs.readFile(filePath, "utf8");
  } catch (error) {
    if (error?.code === "ENOENT") return null;
    throw error;
  }
}

async function readMaxCycleCount() {
  const metricsPath = path.join(ROOT, "reports", "autoloop-metrics.ndjson");
  const [metricsRaw, status, currentCycle, sequenceRaw] = await Promise.all([
    readTextIfPresent(metricsPath),
    readJsonIfPresent(STATUS_FILE),
    readJsonIfPresent(CURRENT_CYCLE_STATUS_FILE),
    readTextIfPresent(CYCLE_SEQUENCE_FILE),
  ]);
  const sequence = sequenceRaw === null ? null : parseCycleSequence(sequenceRaw);
  return resolveResumedCycleCount({
    metricsRaw: metricsRaw ?? "",
    status,
    currentCycle,
    sequence,
  });
}

async function reserveNextCycleIndex() {
  const sequence = nextCycleSequence(runnerState.cycleCount);
  await writeJsonFileAtomic(CYCLE_SEQUENCE_FILE, sequence);
  runnerState.cycleCount = sequence.lastIssued;
  return sequence.lastIssued;
}

main().catch((err) => {
  const message = err instanceof Error ? err.stack || err.message : String(err);
  console.error(message);
  process.exitCode = 1;
});
