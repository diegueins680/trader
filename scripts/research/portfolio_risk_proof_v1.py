#!/usr/bin/env python3
"""Scoped exact-real lemmas and exhaustive grid model; no runtime authority."""
import json
import z3 as z


def check(name, premise, violation):
    solver = z.SolverFor("QF_NRA")
    solver.set(timeout=10000)
    solver.add(premise)
    if solver.check() != z.sat:
        raise AssertionError(name + ": vacuous or unknown premise")
    solver.add(violation)
    if solver.check() != z.unsat:
        raise AssertionError(name + ": violation satisfiable or unknown")
    return {"premise": "sat", "violation": "unsat"}


def binary_max(feasible):
    lo, hi = 0, 1000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def main():
    s, t, w, g, m, v, e, x, y = z.Reals("s t w g m v e x y")
    one = z.RealVal(1)
    member = z.RealVal("1666/10000")
    var = z.RealVal("1/2500")
    tail = z.RealVal("7/200")
    bounds = z.And(s >= 0, s <= one, g >= 0, m >= 0, v >= 0, e >= 0)
    feasible = lambda a: z.And(a * g <= one, a * m <= member,
                               a * a * v <= var, a * e <= tail)
    out = {}
    out["sign_and_amplitude"] = check(
        "sign_and_amplitude", z.And(s >= 0, s <= one),
        z.Or(s * w * w < 0, s * s * w * w > w * w))
    out["downward_closed"] = check(
        "downward_closed", z.And(bounds, t >= 0, t <= s, feasible(s)),
        z.Not(feasible(t)))
    out["zero_feasible"] = check("zero_feasible", bounds, z.Not(feasible(z.RealVal(0))))
    out["shrinkage_nonnegative"] = check(
        "shrinkage_nonnegative", z.And(x >= 0, y >= 0), (4 * x + y) / 5 < 0)
    out["member_bound"] = check(
        "member_bound", z.And(bounds, feasible(s), w <= m, -w <= m),
        z.Or(s * w > member, -s * w > member))
    # A downward-closed subset of 0..1000 containing zero is a prefix.
    # Exhaust all 1001 possible prefix endpoints, not just random examples.
    for k in range(1001):
        if binary_max(lambda n: n <= k) != k:
            raise AssertionError("binary grid counterexample")
    print(json.dumps({"lemmas": out, "gridPrefixes": 1001,
                      "scope": "algebra and abstract grid only; not whole-system refinement"},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
