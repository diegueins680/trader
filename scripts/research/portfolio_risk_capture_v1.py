#!/usr/bin/env python3
"""Capture a prospective daily decision; never trades or backfills.

Requires a separately built, exact-revision portfolio-risk-v1 executable.
Archive must be protected by an independent append-only/timestamped store.
Local exclusive creation is not an independent timestamp attestation.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.parse
import urllib.request
from decimal import Decimal

SYMBOLS = ("AAVEUSDT", "ARBUSDT", "BCHUSDT", "DOGEUSDT", "ETHUSDT",
           "LINKUSDT", "NEARUSDT", "SOLUSDT", "UNIUSDT")
DAY = 86400000
FIRST = dt.date(2026, 12, 2)
LAST = dt.date(2027, 1, 19)


def now_ms():
    return time.time_ns() // 1000000


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def retrieve(symbol, boundary):
    query = urllib.parse.urlencode(dict(symbol=symbol, interval="1d",
                                       startTime=boundary - 61 * DAY,
                                       endTime=boundary - 1, limit=61))
    url = "https://fapi.binance.com/fapi/v1/klines?" + query
    requested = now_ms()
    with urllib.request.urlopen(url, timeout=8) as response:
        raw = response.read(131073)
    received = now_ms()
    if len(raw) > 131072 or received < requested:
        raise ValueError("invalid response size or clock")
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 61:
        raise ValueError("incomplete panel")
    for index, row in enumerate(rows):
        start = boundary - (61 - index) * DAY
        if not isinstance(row, list) or len(row) != 12 or row[0] != start or row[6] != start + DAY - 1:
            raise ValueError("unexpected UTC grid")
    return dict(url=url, requestedMs=requested, receivedMs=received,
                rawSha256=hashlib.sha256(raw).hexdigest(),
                rawUtf8=raw.decode("utf-8"), rows=rows)


def price_units(raw):
    if not isinstance(raw, str) or len(raw) > 32:
        raise ValueError("invalid close")
    value = Decimal(raw)
    if not value.is_finite() or value <= 0 or value > 1000000000:
        raise ValueError("invalid close")
    scaled = value * 100000000
    if scaled != scaled.to_integral_value():
        raise ValueError("close precision")
    return int(scaled)


def trunc_div(n, d):
    return (abs(n) // d) * (-1 if n < 0 else 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    start = now_ms()
    boundary = start // DAY * DAY
    day = dt.datetime.fromtimestamp(boundary / 1000, dt.timezone.utc).date()
    if not FIRST <= day <= LAST or not 60000 <= start - boundary <= 210000:
        raise SystemExit("outside registered live collection window; do not backfill")
    args.archive.mkdir(parents=True, exist_ok=True)
    destination = args.archive / (day.isoformat() + ".json")
    # Reserve the day before I/O, so retries cannot silently replace a failed
    # or partially captured decision. A reserved/incomplete file is missing.
    with destination.open("xb") as out:
        out.write(canonical(dict(status="reserved", startedMs=start)) + b"\n")
        out.flush()
        os.fsync(out.fileno())
        binary = args.binary.resolve(strict=True)
        binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
        data = {s: retrieve(s, boundary) for s in SYMBOLS}
        available = max(v["receivedMs"] for v in data.values())
        decision = now_ms()
        if not boundary + 60000 <= available <= decision <= boundary + 290000:
            raise ValueError("late acquisition; missing decision")
        closes = [[price_units(data[s]["rows"][i][4]) for s in SYMBOLS]
                  for i in range(61)]
        rows = [dict(endMs=boundary - (60 - i) * DAY, availableMs=available,
                     returnsPpm=[trunc_div((q - p) * 1000000, p)
                                 for p, q in zip(closes[i - 1], closes[i])])
                for i in range(1, 61)]
        inputs = dict(decisionMs=decision, symbols=SYMBOLS,
                      requestBp=[1111] * len(SYMBOLS), rows=rows)
        result = subprocess.run([str(binary)], input=canonical(inputs),
                                capture_output=True, check=True, timeout=8)
        finished = now_ms()
        if not decision <= finished <= boundary + 300000:
            raise ValueError("late output; missing decision")
        receipt = dict(status="complete", input=inputs, source=data,
                       binarySha256=binary_hash, finishedMs=finished,
                       output=json.loads(result.stdout))
        out.write(canonical(receipt) + b"\n")
        out.flush()
        os.fsync(out.fileno())


if __name__ == "__main__":
    main()
