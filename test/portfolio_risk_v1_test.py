"""Portfolio risk v1 replay and collector rehearsal on exposed historical data.

Offline: a fake clock and fake kline responses built from the committed closes.
Nothing here contacts Binance, is a prospective observation, or trades.
Set PORTFOLIO_RISK_V1_BINARY to the built research executable to also compare
its scales with the committed exact-grid result; other cases use a stub.
"""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/research"))
import portfolio_risk_capture_v1 as cap
import portfolio_risk_replay_v1 as replay

NOTES = ROOT / replay.NOTES
PANEL = json.loads((NOTES / "binance-closes.json").read_text())
SCALES = json.loads((NOTES / "decision-scales.json").read_text())
REGISTRATION = json.loads((ROOT / replay.REGISTRATION).read_text())
CLOSES = {row[0]: dict(zip(PANEL["symbols"], row[1:])) for row in PANEL["rows"]}
STUB_OUTPUT = {"shrunk": {"scale": {"numerator": 1, "denominator": 2}},
               "diagonal": {"scale": {"numerator": 3, "denominator": 4}}}
RESERVED = b'{"startedMs":'


def klines(url, drop=0, shift=0, close=None):
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    start, end = int(query["startTime"]), int(query["endTime"])
    rows = []
    while start <= end and len(rows) < int(query["limit"]):
        price = close or CLOSES[start + cap.DAY][query["symbol"]]
        rows.append([start + shift, price, price, price, price, "0",
                     start + shift + cap.DAY - 1, "0", 0, "0", "0", "0"])
        start += cap.DAY
    return io.BytesIO(json.dumps(rows[drop:]).encode())


class Rehearsal(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="portfolio-risk-v1-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.archive = self.tmp / "archive"
        self.stub = self.tmp / "stub"
        self.write_stub(0)

    def write_stub(self, status):
        self.stub.write_text("#!%s\nimport sys\nsys.stdin.read()\nprint(%r)\nsys.exit(%d)\n"
                             % (sys.executable, json.dumps(STUB_OUTPUT), status))
        self.stub.chmod(0o755)

    def capture(self, boundary, binary=None, first_ms=61000, step_ms=250, jump_at=None,
                registered_window=False, **response):
        """Run the collector as if started first_ms after the UTC day boundary."""
        calls = [0]

        def now_ms():
            calls[0] += 1
            late = 400000 if jump_at is not None and calls[0] >= jump_at else 0
            return boundary + first_ms + (calls[0] - 1) * step_ms + late

        day = dt.datetime.fromtimestamp(boundary / 1000, dt.timezone.utc).date()
        # The unpatched constants are the registered prospective window.
        window = (dict(FIRST=cap.FIRST, LAST=cap.LAST) if registered_window
                  else dict(FIRST=day, LAST=day))
        argv = ["capture", "--binary", str(binary or self.stub), "--archive", str(self.archive)]
        with patch.object(cap, "now_ms", now_ms), patch.multiple(cap, **window), \
                patch.object(cap.urllib.request, "urlopen",
                             lambda url, timeout=None: klines(url, **response)), \
                patch.object(sys, "argv", argv):
            cap.main()
        return self.archive / (day.isoformat() + ".json")

    def day_file(self, boundary):
        day = dt.datetime.fromtimestamp(boundary / 1000, dt.timezone.utc).date()
        return self.archive / (day.isoformat() + ".json")

    def test_collector_constants_match_registration(self):
        prospective = REGISTRATION["prospective"]
        self.assertEqual(list(cap.SYMBOLS), REGISTRATION["symbols"])
        self.assertEqual(cap.FIRST.isoformat(), prospective["firstOutcomeOpen"])
        self.assertEqual(cap.LAST.isoformat(), prospective["lastOutcomeOpen"])

    def test_replay_reproduces_committed_evidence(self):
        summary = replay.check(ROOT)
        self.assertEqual(summary["decisions"], len(SCALES))
        self.assertEqual(summary["metricsCompared"], 72)

    def test_replay_detects_tampered_evidence(self):
        def tampered(relative, change):
            root = self.tmp / "tampered"
            shutil.rmtree(root, True)
            for source in (replay.NOTES, replay.REGISTRATION, replay.FIXTURE):
                target = root / source
                target.parent.mkdir(parents=True, exist_ok=True)
                if (ROOT / source).is_dir():
                    shutil.copytree(ROOT / source, target)
                else:
                    shutil.copy(ROOT / source, target)
            path = root / relative
            value = json.loads(path.read_text())
            change(value)
            path.write_text(json.dumps(value))
            return root

        def close(v): v["rows"][100][3] = "250.00"
        def scale(v): v[40]["shrunk"] += 1
        def metric(v): v["metrics"]["shrunk"]["10"]["maxDrawdown"] += 1e-9
        def cap_(v): v["dailyVarianceCap"] = "1/2000"
        for relative, change in ((replay.NOTES + "/binance-closes.json", close),
                                 (replay.NOTES + "/decision-scales.json", scale),
                                 (replay.NOTES + "/development-report.json", metric),
                                 (replay.REGISTRATION, cap_)):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                replay.check(tampered(relative, change))

    def test_receipt_binds_inputs_binary_and_output(self):
        boundary = SCALES[-1]["decision"] - REGISTRATION["decisionDelayMs"]
        lines = self.capture(boundary).read_bytes().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["status"], "reserved")
        receipt = json.loads(lines[1])
        self.assertEqual(receipt["status"], "complete")
        self.assertEqual(receipt["output"], STUB_OUTPUT)
        self.assertEqual(receipt["binarySha256"], hashlib.sha256(self.stub.read_bytes()).hexdigest())
        inputs = receipt["input"]
        self.assertEqual(inputs["symbols"], REGISTRATION["symbols"])
        self.assertEqual(inputs["requestBp"], [REGISTRATION["requestBpPerSymbol"]] * 9)
        ends = [row["endMs"] for row in inputs["rows"]]
        self.assertEqual(ends, [boundary - (59 - i) * cap.DAY for i in range(60)])
        units = lambda end: [replay.price_units(CLOSES[end][s]) for s in cap.SYMBOLS]
        for row in inputs["rows"]:
            expected = [replay.trunc_div((q - p) * 1000000, p)
                        for p, q in zip(units(row["endMs"] - cap.DAY), units(row["endMs"]))]
            self.assertEqual(row["returnsPpm"], expected)
            self.assertLessEqual(row["endMs"], row["availableMs"])
            self.assertLessEqual(row["availableMs"], inputs["decisionMs"])
        self.assertLessEqual(boundary + REGISTRATION["decisionDelayMs"], inputs["decisionMs"])
        self.assertLessEqual(inputs["decisionMs"] - boundary, REGISTRATION["maxLastBarAgeMs"])
        self.assertLessEqual(inputs["decisionMs"], receipt["finishedMs"])
        for symbol, source in receipt["source"].items():
            self.assertEqual(hashlib.sha256(source["rawUtf8"].encode()).hexdigest(), source["rawSha256"])
            self.assertIn("symbol=" + symbol, source["url"])

    def test_duplicate_day_is_refused_and_receipt_kept(self):
        boundary = SCALES[-1]["decision"] - 60000
        path = self.capture(boundary)
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.capture(boundary)
        self.assertEqual(path.read_bytes(), before)

    def test_outside_window_or_launch_slot_creates_nothing(self):
        boundary = SCALES[-1]["decision"] - 60000
        cases = (dict(registered_window=True), dict(first_ms=59999), dict(first_ms=210001))
        for case in cases:
            with self.subTest(case=case), self.assertRaises(SystemExit):
                self.capture(boundary, **case)
        self.assertFalse(self.archive.exists() and any(self.archive.iterdir()))

    def test_failed_capture_leaves_only_a_reservation(self):
        boundary = SCALES[-1]["decision"] - 60000
        cases = (("incomplete panel", ValueError, dict(drop=1)),
                 ("shifted grid", ValueError, dict(shift=1)),
                 ("over-precise close", ValueError, dict(close="1.123456789")),
                 ("non-positive close", ValueError, dict(close="0")),
                 ("late acquisition", ValueError, dict(step_ms=15000)),
                 ("late output", ValueError, dict(jump_at=21)),
                 ("binary failure", subprocess.CalledProcessError, dict(binary_status=1)))
        for name, error, case in cases:
            with self.subTest(name=name):
                shutil.rmtree(self.archive, True)
                self.write_stub(case.pop("binary_status", 0))
                with self.assertRaises(error):
                    self.capture(boundary, **case)
                content = self.day_file(boundary).read_bytes()
                self.assertTrue(content.startswith(RESERVED) and content.count(b"\n") == 1, content[:80])
                with self.assertRaises(FileExistsError):
                    self.capture(boundary)

    def test_real_binary_matches_committed_exact_grid_scales(self):
        binary = os.environ.get("PORTFOLIO_RISK_V1_BINARY")
        if not binary:
            self.skipTest("PORTFOLIO_RISK_V1_BINARY is not set; stub cases still ran")
        for want in SCALES[:2] + SCALES[-2:]:
            with self.subTest(decision=want["decision"]):
                path = self.capture(want["decision"] - 60000, binary=Path(binary))
                output = json.loads(path.read_bytes().splitlines()[1])["output"]
                for mode in ("shrunk", "diagonal"):
                    scale = output[mode]["scale"]
                    self.assertEqual(scale["numerator"] * 1000, want[mode] * scale["denominator"])
                    self.assertLessEqual(len(output[mode]["weights"]), 9)


if __name__ == "__main__":
    unittest.main()
