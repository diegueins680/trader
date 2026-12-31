import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const RESEARCH_DIR = fileURLToPath(new URL("../scripts/research/", import.meta.url));

function python(program) {
  const result = spawnSync("python3", ["-c", program, RESEARCH_DIR], { encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr);
  return result.stdout;
}

test("sentiment collector stores point-in-time rows and is idempotent", () => {
  const program = String.raw`
import io, sys, tempfile, urllib.error, zipfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import alternative_data as alt
import collect_sentiment as cs

HOUR = cs.HOUR_MS
NOW = 1_800_000_000_000 + 30 * 60_000          # half past an hour
TOP = NOW // HOUR * HOUR
state = {"fed_bid": "0.61", "dvol_close": 58.4}

def fetch(url, params):
    if "deribit" in url:
        # one closed candle, one still forming
        return {"result": {"data": [[TOP - HOUR, 60, 61, 58, state["dvol_close"]], [TOP, 58, 59, 57, 57.5]]}}
    if "polymarket" in url:
        return [{"startDate": "2026-07-30T00:00:00Z", "markets": [
            {"slug": "fed-cut-jan", "active": True, "closed": False, "volumeNum": "9",
             "bestBid": state["fed_bid"], "bestAsk": "0.63", "lastTradePrice": "0.5"},
            {"slug": "wide-book", "active": True, "closed": False, "volumeNum": "5",
             "bestBid": "0.10", "bestAsk": "0.90", "lastTradePrice": "0.4"},
            {"slug": "closed-one", "active": True, "closed": True, "bestBid": "0.5", "bestAsk": "0.5"},
        ]}]
    if "kalshi" in url:
        mk = lambda event, close, ticker: {"status": "active", "event_ticker": event, "close_time": close,
            "ticker": ticker, "open_time": "2026-09-18T15:00:00Z",
            "yes_bid_dollars": "0.2200", "yes_ask_dollars": "0.2600", "last_price_dollars": "0.2000"}
        return {"markets": [mk("E-1", "2027-01-27T00:00:00Z", "E-1-A"), mk("E-2", "2027-03-17T00:00:00Z", "E-2-A"),
                            mk("E-3", "2027-04-28T00:00:00Z", "E-3-A")]}
    if "stlouisfed" in url:
        assert params["api_key"] == "k" and params["realtime_end"] == "9999-12-31"
        return {"observations": [
            {"date": "2026-12-01", "realtime_start": "2026-12-02", "value": "4.10"},
            {"date": "2026-12-01", "realtime_start": "2026-12-09", "value": "4.12"},
            {"date": "2026-12-02", "realtime_start": "2026-12-03", "value": "."},
            {"date": "2026-12-08", "realtime_start": "2026-12-09", "value": "4.20"},
            {"date": "2026-12-01", "realtime_start": "2026-12-15", "value": "4.11"},
            {"date": "2026-12-08", "realtime_start": "2026-12-16", "value": "4.21"},
        ]}
    raise AssertionError(url)

MISSING = cs._gdelt_stamp(TOP - 3 * HOUR + 2 * 900_000)       # second quarter of one hour never published
files = []

def fetch_file(url):
    assert url.startswith("https://data.gdeltproject.org/gdeltv2/") and url.endswith(".gkg.csv.zip"), url
    files.append(url)
    if MISSING in url:
        return None
    line = lambda link, themes, tone: "\t".join(["id", "stamp", "1", "site", link, "", "", themes, ""] + [""] * 6 + [f"{tone},1,2"])
    body = "\n".join([
        line("http://a/x", "TAX_X;ECON_BITCOIN", -2.0),
        line("http://a/crypto-rally", "TAX_X", -1.0),          # matched by its URL only
        line("http://a/y", "ARMEDCONFLICT;TAX_X", -4.0),
        line("http://a/z", "TAX_X", 1.0),
        "short\trow",
    ]) + "\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("x.gkg.csv", body)
    return buffer.getvalue()

with tempfile.TemporaryDirectory() as tmp:
    cache = Path(tmp) / "sentiment.csv"
    run = lambda now, key="k": cs.run(cache, fetch=fetch, fetch_file=fetch_file, now_ms=now, fred_key=key)
    first = run(NOW)
    assert first["state"] == "ok" and first["failedSources"] == 0, first
    rows = alt.read_cache(cache)
    by = lambda source: [r for r in rows if r.source.startswith(source)]

    # DVOL: only the closed candle, available exactly at its close.
    (dvol,) = [r for r in by("deribit") if r.entity == "BTC"]
    assert (dvol.eventTime, dvol.timestamp, dvol.value, dvol.availabilityMode) == (TOP - HOUR, TOP, 58.4, "explicit")

    # Prediction markets: mid of a tight book, last trade for a wide one, first seen now.
    poly = {r.metric: r for r in by("polymarket-fed")}
    assert set(poly) == {"fed-cut-jan", "wide-book"} and poly["fed-cut-jan"].value == 0.62 and poly["wide-book"].value == 0.4
    assert all(r.timestamp == NOW and r.availabilityMode == "first_seen" for r in poly.values())
    assert {r.metric for r in by("kalshi")} == {"E-1-A", "E-2-A"}       # nearest two events only
    assert all(r.value == 0.24 for r in by("kalshi"))

    # GDELT: an hour is its four bulk files, available 15 minutes after it ends; an hour
    # with an unpublished file is left out.
    crypto = {(r.eventTime, r.metric): r for r in by("gdelt-crypto")}
    latest = crypto[(TOP - HOUR, "news_tone")]
    assert (latest.value, latest.timestamp, latest.availabilityMode) == (-1.5, TOP + 900_000, "explicit")
    assert crypto[(TOP - HOUR, "news_volume_share")].value == 50.0
    assert {r.eventTime for r in by("gdelt")} == {TOP - k * HOUR for k in range(1, 25)} - {TOP - 3 * HOUR}
    assert {r.metric for r in by("gdelt-monetary_policy")} == {"news_volume_share"}   # no article, so no tone
    assert {r.value for r in by("gdelt-geopolitical_risk") if r.metric == "news_tone"} == {-4.0}
    assert len(files) == 23 * 4 + 2

    # FRED: each vintage is its own release, available the day after it was published.
    fred = sorted((r.revision, r.value, r.timestamp - alt._timestamp_ms(r.revision)) for r in by("fred") if r.metric == "dgs10")
    # A later correction of an older date is not stored (it would become the panel's level);
    # a revision of the newest date is.
    assert fred == [("2026-12-02", 4.10, cs.DAY_MS), ("2026-12-09", 4.12, cs.DAY_MS), ("2026-12-09", 4.20, cs.DAY_MS),
                    ("2026-12-16", 4.21, cs.DAY_MS)], fred
    levels = [r.value for r in sorted((r for r in by("fred") if r.metric == "dgs10"), key=lambda r: (r.timestamp, r.eventTime))]
    assert levels[-1] == 4.21 and 4.11 not in levels

    # Only DVOL is symbol-scoped: a BTC panel keeps every global source and drops ETH's index.
    scoped = alt._eligible_panel_observations(rows, last_close=NOW + 30 * cs.DAY_MS, symbol="BTCUSDT", base_symbol="BTC")
    assert {r.source.split("-")[0] for r in scoped} == {"deribit", "polymarket", "kalshi", "gdelt", "fred"}
    assert {r.entity for r in scoped} == {"BTC", ""} and any(r.entity == "ETH" for r in rows)

    # A second run an hour later adds nothing when nothing changed.
    count = len(rows)
    del files[:]
    second = run(NOW + HOUR)
    assert second["newRows"] == 7, second            # two DVOL candles and one GDELT hour that closed meanwhile
    assert len(files) == 4 + 2, files                # stored hours are not downloaded again; the gap is retried
    # A changed price is a new first-seen row; the old one keeps its time.
    state["fed_bid"] = "0.63"
    third = run(NOW + 2 * HOUR)
    history = sorted((r.timestamp, r.value) for r in alt.read_cache(cache) if r.source == "polymarket-fed" and r.metric == "fed-cut-jan")
    assert history == [(NOW, 0.62), (NOW + 2 * HOUR, 0.63)], history

    # A provider rewriting a closed candle is dropped, not allowed to fail the batch.
    state["dvol_close"] = 99.0
    fourth = cs.run(cache, sources=("deribit", "kalshi"), fetch=fetch, now_ms=NOW + 2 * HOUR, fred_key="")
    assert fourth["explicitConflictsDropped"] >= 1 and fourth["state"] == "ok", fourth
    assert not [r for r in alt.read_cache(cache) if r.source == "deribit-dvol" and r.value == 99.0]

    # Without a key FRED is skipped, and one failing source leaves the rest intact.
    def broken(url, params):
        if "kalshi" in url:
            raise ValueError("boom")
        return fetch(url, params)
    fifth = cs.run(cache, fetch=broken, fetch_file=fetch_file, now_ms=NOW + 3 * HOUR, fred_key="")
    status = {s["source"]: s["status"] for s in fifth["sources"]}
    assert status == {"deribit": "ok", "polymarket": "ok", "kalshi": "error", "gdelt": "ok", "fred": "skipped"}, status
    assert fifth["state"] == "degraded" and fifth["failedSources"] == 1

    # A download that fails midway keeps the hours already built; failing at once is an error.
    def flaky(url):
        if len(files) >= 8:
            raise urllib.error.URLError("down")
        return fetch_file(url)
    del files[:]
    partial = cs.run(Path(tmp) / "partial.csv", sources=("gdelt",), fetch_file=flaky, now_ms=NOW)
    assert partial["state"] == "ok" and partial["newRows"] == 10, partial
    dead = cs.run(Path(tmp) / "dead.csv", sources=("gdelt",), fetch_file=flaky, now_ms=NOW)
    assert dead["state"] == "degraded" and dead["newRows"] == 0, dead

    # Without a fixed clock, a slow run stamps each first-seen row after its own response.
    ticks = iter(range(NOW + 10 * HOUR, NOW + 10 * HOUR + 10_000_000, 1000))
    real_time, cs.time.time = cs.time.time, lambda: next(ticks) / 1000
    try:
        slow = Path(tmp) / "slow.csv"
        cs.run(slow, sources=("polymarket", "kalshi"), fetch=fetch, fred_key="")
    finally:
        cs.time.time = real_time
    seen = {r.source: r.timestamp for r in alt.read_cache(slow)}
    assert len(set(seen.values())) == len(seen) == 4, seen                 # three tags and one series, four clocks
    assert seen["polymarket-fed"] < seen["polymarket-economy"] < seen["polymarket-geopolitics"] < seen["kalshi-kxfed"]

    path = cs.write_status(cache, fifth)
    assert path.name == "sentiment-last-run.json" and path.parent.name == ".collector"
print("ok")
`;
  assert.match(python(program), /ok/);
});

test("sentiment LaunchAgent keeps source overrides", () => {
  const home = mkdtempSync(join(tmpdir(), "sentiment-agent-"));
  try {
    const result = spawnSync(
      "bash",
      [fileURLToPath(new URL("../scripts/research/install-sentiment-launchagent.sh", import.meta.url)), "write-plist"],
      {
        encoding: "utf8",
        env: {
          ...process.env,
          HOME: home,
          TRADER_SENTIMENT_CACHE: join(home, "cache", "sentiment.csv"),
          TRADER_SENTIMENT_POLYMARKET_TAGS: "fed crypto",
          TRADER_SENTIMENT_KALSHI_SERIES: "",
        },
      },
    );
    assert.equal(result.status, 0, result.stderr);
    const plist = readFileSync(join(home, "Library", "LaunchAgents", "ai.openclaw.trader.research-sentiment.plist"), "utf8");
    assert.match(plist, /<key>TRADER_SENTIMENT_POLYMARKET_TAGS<\/key>\s*<string>fed crypto<\/string>/);
    assert.doesNotMatch(plist, /TRADER_SENTIMENT_KALSHI_SERIES/);
    assert.match(plist, /<key>TRADER_SENTIMENT_CACHE<\/key>/);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("sentiment collector is not imported by trading, backtest or formal code", () => {
  const result = spawnSync(
    "git",
    ["grep", "-l", "collect_sentiment", "--", "haskell", "scripts/formal", "formal", "deploy"],
    { encoding: "utf8", cwd: fileURLToPath(new URL("..", import.meta.url)) },
  );
  assert.equal(result.stdout.trim(), "");
});
