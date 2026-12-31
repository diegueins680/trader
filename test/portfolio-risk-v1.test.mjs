import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";

test("portfolio risk v1: committed historical evidence reproduces and the collector rehearsal fails closed", () => {
  const result = spawnSync("python3", ["test/portfolio_risk_v1_test.py"], {
    encoding: "utf8",
    timeout: 300_000,
  });
  assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
});
