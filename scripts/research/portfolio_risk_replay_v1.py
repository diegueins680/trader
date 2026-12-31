#!/usr/bin/env python3
"""Reproduce the registered historical replay from committed files only.

Recomputes every development decision scale by exhaustive exact-rational grid
search (no binary search, no Haskell) and the development-report accounting,
then compares both with the committed evidence and with the Haskell fixture.
Exposed development data only: no network, no prospective outcome, no trading
authority, and no claim beyond agreement with the committed files.

Accounting convention (the one the committed report reproduces under):
decision t sees the 60 return rows ending at its day boundary and holds
scale_t * 1111 bp in each symbol over the next close-to-close row. Turnover is
the absolute weight change from the previous target after it drifted with that
row's returns; the first decision trades from cash. Net return is
(1 - turnover * costBp / 10000) * (1 + gross) - 1. Volatility is the sample
standard deviation of net daily returns.
"""
import argparse
import datetime as dt
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
NOTES = "research-notes/portfolio-risk-v1-2026-11-30"
REGISTRATION = "research-notes/registrations/portfolio-risk-v1.json"
FIXTURE = "haskell/test/PortfolioRiskFixture.hs"
DAY = 86400000
TOLERANCE = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(root, relative):
    return json.loads((root / relative).read_text(encoding="utf-8"))


def price_units(raw):
    require(isinstance(raw, str) and len(raw) <= 32, "invalid close")
    scaled = Decimal(raw) * 100000000
    require(scaled.is_finite() and scaled > 0 and
            scaled == scaled.to_integral_value(), "invalid close")
    return int(scaled)


def trunc_div(n, d):
    return (abs(n) // d) * (-1 if n < 0 else 1)


def sample_variance(xs):
    mu = sum(xs) / len(xs)
    return sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)


def grid_scales(window, request_bp, reg):
    """Largest feasible k for both covariance modes, by scanning all k."""
    weights = [Fraction(bp, 10000) for bp in request_bp]
    returns = [[Fraction(x, 1000000) for x in row] for row in window]
    projected = [sum(w * r for w, r in zip(weights, row)) for row in returns]
    diagonal = sum(w * w * sample_variance([row[j] for row in returns])
                   for j, w in enumerate(weights))
    shrink = Fraction(reg["covarianceDiagonalShrinkage"])
    shrunk = (1 - shrink) * sample_variance(projected) + shrink * diagonal
    tail = reg["tailCount"]
    shortfall = max(Fraction(0), -sum(sorted(projected)[:tail]) / tail)
    gross = sum(abs(w) for w in weights)
    largest = max(abs(w) for w in weights)
    grid = reg["scaleGrid"]

    def best(variance):
        feasible = [k for k in range(grid + 1)
                    if Fraction(k, grid) * gross <= Fraction(reg["grossCapBp"], 10000)
                    and Fraction(k, grid) * largest <= Fraction(reg["memberCapBp"], 10000)
                    and Fraction(k, grid) ** 2 * variance <= Fraction(reg["dailyVarianceCap"])
                    and Fraction(k, grid) * shortfall <= Fraction(reg["dailyExpectedShortfallCap"])]
        # Zero is always feasible, so the list is never empty.
        return max(feasible)

    return best(shrunk), best(diagonal)


def account(scales, outcomes, request_bp, cost_bp, grid):
    equity, peak, drawdown, turnover = 1.0, 1.0, 0.0, 0.0
    daily, grosses = [], []
    held = [0.0] * len(request_bp)
    for k, row in zip(scales, outcomes):
        target = [bp / 10000 * k / grid for bp in request_bp]
        traded = sum(abs(a - b) for a, b in zip(target, held))
        gross = sum(w * r / 1000000 for w, r in zip(target, row))
        net = (1 - traded * cost_bp / 10000) * (1 + gross) - 1
        daily.append(net)
        grosses.append(sum(target))
        turnover += traded
        equity *= 1 + net
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        held = [w * (1 + r / 1000000) / (1 + gross) for w, r in zip(target, row)]
    mean = sum(daily) / len(daily)
    return dict(terminalReturn=equity - 1,
                dailyVolatility=math.sqrt(sum((x - mean) ** 2 for x in daily) / (len(daily) - 1)),
                worstDailyLoss=max(0.0, -min(daily)),
                maxDrawdown=drawdown,
                meanGross=sum(grosses) / len(grosses),
                turnover=turnover)


def pair_correlations(rows):
    columns = list(zip(*rows))
    out = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
            out.append(cov / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)))
    return out


def iso(ms):
    moment = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def haskell_fixture(root):
    text = (root / FIXTURE).read_text(encoding="utf-8")
    closes = [(int(end), [int(x) for x in values.split(",")])
              for end, values in re.findall(r"\((\d+), \[([\d, ]+)\]\)", text)]
    scales = [(int(a), int(b)) for a, b in
              re.findall(r"^\s+[\[,] \((\d+), (\d+)\)$", text.split("fixtureScales =")[1], re.M)]
    return closes, scales


def replay(root=ROOT):
    root = Path(root)
    reg = read_json(root, REGISTRATION)
    panel = read_json(root, NOTES + "/binance-closes.json")
    symbols = reg["symbols"]
    require(panel["symbols"] == symbols and panel["columns"] == ["endMs"] + symbols,
            "panel universe differs from registration")
    ends = [row[0] for row in panel["rows"]]
    require(all(end % DAY == 0 for end in ends) and
            all(b - a == DAY for a, b in zip(ends, ends[1:])), "panel is not a contiguous UTC daily grid")
    closes = [[price_units(x) for x in row[1:]] for row in panel["rows"]]
    require(all(len(row) == len(symbols) for row in closes), "ragged panel")
    returns = [[trunc_div((q - p) * 1000000, p) for p, q in zip(before, after)]
               for before, after in zip(closes, closes[1:])]
    lookback = reg["lookbackReturns"]
    request_bp = [reg["requestBpPerSymbol"]] * len(symbols)
    decisions = []
    for t in range(lookback, len(returns)):
        shrunk, diagonal = grid_scales(returns[t - lookback:t], request_bp, reg)
        decisions.append(dict(outcomeEnd=ends[t + 1], decision=ends[t] + reg["decisionDelayMs"],
                              shrunk=shrunk, diagonal=diagonal))
    outcomes = returns[lookback:]
    grid = reg["scaleGrid"]
    series = dict(cash=[0] * len(decisions), unscaled=[grid] * len(decisions),
                  diagonal=[d["diagonal"] for d in decisions],
                  shrunk=[d["shrunk"] for d in decisions])
    correlations = pair_correlations(returns[-lookback:])
    report = dict(
        symbols=symbols, sourceBarsPerSymbol=len(closes), returnRows=len(returns),
        decisions=len(decisions), firstOutcomeEnd=iso(decisions[0]["outcomeEnd"]),
        lastOutcomeEnd=iso(decisions[-1]["outcomeEnd"]),
        last60MeanPairCorrelation=sum(correlations) / len(correlations),
        last60MinPairCorrelation=min(correlations), last60MaxPairCorrelation=max(correlations),
        scaleMin=min(series["shrunk"]) / grid, scaleMax=max(series["shrunk"]) / grid,
        metrics={name: {str(bp): account(scales, outcomes, request_bp, bp, grid)
                        for bp in reg["costSensitivityBp"]}
                 for name, scales in series.items()})
    return decisions, report, list(zip(ends, closes))


def differences(expected, actual, path=""):
    """Paths where the committed and recomputed values differ or only one exists."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        return [d for key in sorted(set(expected) | set(actual))
                for d in (differences(expected[key], actual[key], path + "/" + key)
                          if key in expected and key in actual else [path + "/" + key])]
    if isinstance(expected, float) or isinstance(actual, float):
        same = (isinstance(expected, (int, float)) and isinstance(actual, (int, float)) and
                abs(expected - actual) <= TOLERANCE)
        return [] if same else [path]
    return [] if expected == actual else [path]


def check(root=ROOT):
    root = Path(root)
    decisions, report, closes = replay(root)
    committed = read_json(root, NOTES + "/development-report.json")
    # Prose fields describe how the committed file was produced; compare evidence only.
    evidence = {k: v for k, v in committed.items() if k not in ("source", "limitations")}
    require(set(evidence) == set(report), "development report fields differ")
    mismatches = differences(evidence, report)
    require(not mismatches, "development report differs: " + ", ".join(mismatches[:5]))
    require(decisions == read_json(root, NOTES + "/decision-scales.json"),
            "decision scales differ from committed exact grid result")
    fixture_closes, fixture_scales = haskell_fixture(root)
    require(fixture_closes == closes, "Haskell fixture closes differ from committed panel")
    require(fixture_scales == [(d["shrunk"], d["diagonal"]) for d in decisions],
            "Haskell fixture scales differ from exact grid result")
    return dict(decisions=len(decisions), reportFields=len(evidence),
                metricsCompared=sum(len(m) for by_cost in report["metrics"].values()
                                    for m in by_cost.values()),
                tolerance=TOLERANCE,
                scope="committed exposed development data only; not prospective evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout root to read")
    parser.add_argument("--print-report", action="store_true",
                        help="print the recomputed report instead of the comparison summary")
    args = parser.parse_args()
    try:
        result = replay(args.root)[1] if args.print_report else check(args.root)
    except (ValueError, LookupError, ArithmeticError, OSError) as error:
        # Malformed or missing evidence is a failed reproduction, not a crash.
        print("Portfolio risk replay mismatch: " + (str(error) or type(error).__name__))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
