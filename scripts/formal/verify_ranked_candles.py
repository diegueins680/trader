"""Standalone verification of ranked candle rules in deployed commit c3f532ce."""
from hashlib import sha256
from pathlib import Path
import subprocess

import z3

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "Main.hs": "0d58ac2b1df2296c61478845c6b45d6265258d81115ed37c05791398f9f2a76c",
    "Trader/LiveOrderIntent.hs": "9cb19958268c700aa2cd9ed63e3dea393baceaa36c8443feb324ac492c34ba5e",
    "Trader/NeuralGovernor.hs": "25151adb098879d4d64fda062fc11b3a82a00e816dd7feca31b256fd2b83e492",
    "Trader/BinanceIntervals.hs": "82c7b0e8b1023a2655b3d40f9f43d0f6880c8b4251f989bd30c69a605b88fee8",
}


def prove(label, premises, claim):
    solver = z3.Solver()
    solver.set(timeout=20_000)
    solver.add(*premises)
    if solver.check() != z3.sat:
        raise RuntimeError(f"{label}: inconsistent or unresolved premises")
    solver.add(z3.Not(claim))
    result = solver.check()
    if result != z3.unsat:
        raise RuntimeError(f"{label}: {result}")
    print(f"UNSAT counterexample query: {label}", flush=True)


def check_reward_targets():
    # For any allowed action set, lo and hi are the extreme net returns after
    # costs and funding. Quantifying over all bounded action returns also
    # covers both long-only and long/short menus and tied extrema.
    lo, hi, a, b, clip, penalty = z3.Reals("lo hi a b clip penalty")
    premises = [lo <= a, a <= b, b <= hi, clip > 0, penalty >= 0]
    midpoint = (lo + hi) / 2

    def reward(outcome):
        delta = outcome - midpoint
        raw = z3.If(delta < 0, delta * penalty, delta)
        return z3.If(raw < -clip, -clip, z3.If(raw > clip, clip, raw))

    prove("exact-real reward preserves weak action ordering", premises, reward(a) <= reward(b))
    prove("exact-real distinct extrema have opposite signs", premises + [lo < hi, penalty > 0],
          z3.And(reward(lo) < 0, reward(hi) > 0))
    prove("tied market outcomes have zero relative target", premises + [lo == hi], reward(a) == 0)


def check_shadow_gate():
    source = (ROOT / "haskell/app/Trader/NeuralGovernor.hs").read_text()
    # Translate the deployed conjunction. Fail closed on any unrecognized term.
    gate = source.split("\n        enforced =\n", 1)[1].split("\n        reason", 1)[0]
    ready, promoted, rolled_back = z3.Bools("ready promoted rolled_back")
    mode = z3.Int("rollout_mode")  # observe=0, shadow=1, enforce=2
    terms = {"ready": ready, "promoted": promoted,
             "ngcRolloutMode cfg == NeuralGovernorEnforce": mode == 2,
             "not (ngsRolledBack state)": z3.Not(rolled_back)}
    enforce = z3.And(*(terms[term.strip()] for term in gate.split("&&")))
    prove("shadow mode cannot enable the enforcement gate", [mode == 1], z3.Not(enforce))
    prove("rolled-back policy cannot enable the enforcement gate", [rolled_back], z3.Not(enforce))


def main():
    for filename, expected in SOURCES.items():
        if sha256((ROOT / "haskell/app" / filename).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Review the changed implementation before reusing this proof: {filename}")
    if z3.get_version_string() != "4.15.4":
        raise SystemExit("Use the Z3 version pinned in scripts/formal/requirements.txt")
    check_reward_targets()
    check_shadow_gate()
    subprocess.run(["cabal", "exec", "--", "runghc", "-iapp", "-itest",
                    str(Path(__file__).with_name("RankedCandleProbe.hs").resolve())],
                   cwd=ROOT / "haskell", check=True)


if __name__ == "__main__":
    main()
