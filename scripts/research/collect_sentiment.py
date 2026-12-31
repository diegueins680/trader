#!/usr/bin/env python3
"""Collect market-sentiment and world-news series into a point-in-time cache.

One run fetches five public sources and merges them into
``data/research/sentiment-observations.csv`` in the ``alternative_data`` cache
schema, so ``alternative_data.py panel --cache`` can align them to bars.

Sources (all read-only, no account data):

* ``deribit``    hourly BTC/ETH DVOL implied-volatility index candles (the only
                 symbol-scoped rows; every other source is global)
* ``polymarket`` yes-probabilities of the busiest open markets per topic tag
* ``kalshi``     yes-probabilities of the nearest events of each series
* ``gdelt``      hourly news tone and coverage share per query
* ``fred``       macro series with their release vintages (needs an API key)

Availability rules. A closed DVOL candle is a traded index that is not
revised, so it is available at its close. A FRED vintage is available the day
after its ``realtime_start``. Everything else is stamped with the time this
collector received the value (read after each response, not at the start of
the run): prediction-market prices are logged as a change
log (one row when the value changes, and at least one per UTC day), and GDELT
hours are only recorded once they are two hours old.

This is research plumbing. Nothing here is read by the trading or backtest
paths.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

import alternative_data as alt

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT_DIR / "data" / "research" / "sentiment-observations.csv"
STATUS_NAME = "sentiment-last-run.json"
USER_AGENT = "trader-research-collector/1.0"
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
SOURCES = ("deribit", "polymarket", "kalshi", "gdelt", "fred")

DEFAULT_DERIBIT_CURRENCIES = ("BTC", "ETH")
DEFAULT_POLYMARKET_TAGS = ("fed", "economy", "geopolitics")
DEFAULT_KALSHI_SERIES = ("KXFED",)
DEFAULT_GDELT_QUERIES = {
    "crypto": "(bitcoin OR cryptocurrency OR ethereum)",
    "monetary_policy": '("federal reserve" OR "interest rates" OR inflation)',
    "geopolitical_risk": "(war OR sanctions OR tariffs)",
}
DEFAULT_FRED_SERIES = ("DGS10", "DGS2", "DTWEXBGS", "VIXCLS", "WALCL", "RRPONTSYD")
POLYMARKET_EVENTS_PER_TAG = 4
POLYMARKET_MARKETS_PER_EVENT = 12
KALSHI_EVENTS_PER_SERIES = 2
GDELT_SETTLE_MS = 2 * HOUR_MS
GDELT_PAUSE_SECONDS = 6.0
GDELT_ATTEMPTS = 2

Fetch = Callable[[str, Mapping[str, str]], Any]
Clock = Callable[[], int]


def http_json(url: str, params: Mapping[str, str]) -> Any:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{url}?{query}" if query else url, headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        body = response.read().decode("utf-8", "replace")
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        raise ValueError(f"response is not JSON: {body[:80]!r}") from error


def _observation(
    *,
    source: str,
    family: str,
    metric: str,
    entity: str,
    value: float,
    event_time: int,
    available: int,
    ingested_at: int,
    mode: str,
    revision: str = "",
    unit: str = "",
    aggregation: str = "last",
    transform: str = "zscore",
    max_age_ms: int | None = None,
) -> alt.Observation:
    if not math.isfinite(value):
        raise ValueError("value is not finite")
    return alt.Observation(
        timestamp=available,
        eventTime=event_time,
        source=source,
        family=family,
        metric=metric,
        entity=entity,
        value=float(value),
        unit=unit,
        revision=revision,
        ingestedAt=ingested_at,
        aggregation=aggregation,
        transform=transform,
        polarity=1.0,
        maxAgeMs=max_age_ms,
        minHistory=20,
        availabilityMode=mode,
    )


def _utc_day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# --- Deribit DVOL -----------------------------------------------------------


def parse_dvol(payload: Any, currency: str, now_ms: int) -> list[alt.Observation]:
    rows = payload["result"]["data"]
    out = []
    for row in rows:
        start, close = int(row[0]), _number(row[4])
        end = start + HOUR_MS
        if close is None or end > now_ms - 60_000:  # skip the candle still forming
            continue
        out.append(
            _observation(
                source="deribit-dvol",
                family="options_vol",
                metric="dvol",
                entity=currency,
                value=close,
                event_time=start,
                available=end,
                ingested_at=now_ms,
                mode="explicit",
                unit="annualized_percent",
                max_age_ms=6 * HOUR_MS,
            )
        )
    return out


def collect_deribit(fetch: Fetch, clock: Clock, currencies: Sequence[str], backfill_days: int) -> list[alt.Observation]:
    out: list[alt.Observation] = []
    for currency in currencies:
        end = clock()
        start = end - max(2, backfill_days) * DAY_MS
        while end > start:  # the endpoint pages backwards, 1000 candles at a time
            chunk_start = max(start, end - 1000 * HOUR_MS)
            payload = fetch(
                "https://www.deribit.com/api/v2/public/get_volatility_index_data",
                {
                    "currency": currency,
                    "resolution": "3600",
                    "start_timestamp": str(chunk_start),
                    "end_timestamp": str(end),
                },
            )
            out.extend(parse_dvol(payload, currency, clock()))
            end = chunk_start
    return out


# --- Prediction markets -----------------------------------------------------


def _probability(bid: Any, ask: Any, last: Any) -> float | None:
    b, a, l = _number(bid), _number(ask), _number(last)
    if b is not None and a is not None and 0 <= b <= a <= 1 and a - b <= 0.2:
        return round((a + b) / 2, 3)
    if l is not None and 0 <= l <= 1:
        return round(l, 3)
    return None


def _change_log_row(source: str, market: str, value: float, opened_ms: int, now_ms: int) -> alt.Observation:
    # The release key is (market, UTC day): the cache keeps a new row only when
    # the value differs from the last one recorded for that day. The market id
    # is the metric and the entity stays empty: panels read ``entity`` as a
    # traded symbol, and these rows are global.
    return _observation(
        source=source,
        family="prediction_market",
        metric=market,
        entity="",
        value=value,
        event_time=min(opened_ms, now_ms),
        available=now_ms,
        ingested_at=now_ms,
        mode="first_seen",
        revision=_utc_day(now_ms),
        unit="probability",
        transform="raw",
        max_age_ms=2 * DAY_MS,
    )


def parse_polymarket(events: Any, tag: str, now_ms: int) -> list[alt.Observation]:
    out = []
    for event in events[:POLYMARKET_EVENTS_PER_TAG]:
        markets = [m for m in event.get("markets", []) if m.get("active") and not m.get("closed")]
        markets.sort(key=lambda m: -(_number(m.get("volumeNum")) or 0.0))
        for market in markets[:POLYMARKET_MARKETS_PER_EVENT]:
            value = _probability(market.get("bestBid"), market.get("bestAsk"), market.get("lastTradePrice"))
            slug = str(market.get("slug") or "").strip()
            if value is None or not slug:
                continue
            try:
                opened = alt._timestamp_ms(market.get("startDate") or event.get("startDate"))
            except (TypeError, ValueError):
                opened = now_ms
            out.append(_change_log_row(f"polymarket-{tag}", slug, value, opened, now_ms))
    return out


def collect_polymarket(fetch: Fetch, clock: Clock, tags: Sequence[str]) -> list[alt.Observation]:
    out: list[alt.Observation] = []
    for tag in tags:
        events = fetch(
            "https://gamma-api.polymarket.com/events",
            {
                "closed": "false",
                "active": "true",
                "tag_slug": tag,
                "order": "volume24hr",
                "ascending": "false",
                "limit": str(POLYMARKET_EVENTS_PER_TAG),
            },
        )
        if not isinstance(events, list):
            raise ValueError("polymarket events response is not a list")
        out.extend(parse_polymarket(events, tag, clock()))
    return out


def parse_kalshi(payload: Any, series: str, now_ms: int) -> list[alt.Observation]:
    markets = [m for m in payload.get("markets", []) if m.get("status") == "active"]
    events = sorted({(m.get("close_time") or "", m.get("event_ticker") or "") for m in markets})
    keep = {ticker for _, ticker in events[:KALSHI_EVENTS_PER_SERIES]}
    out = []
    for market in markets:
        if market.get("event_ticker") not in keep:
            continue
        value = _probability(
            market.get("yes_bid_dollars"), market.get("yes_ask_dollars"), market.get("last_price_dollars")
        )
        ticker = str(market.get("ticker") or "").strip()
        if value is None or not ticker:
            continue
        try:
            opened = alt._timestamp_ms(market.get("open_time"))
        except (TypeError, ValueError):
            opened = now_ms
        out.append(_change_log_row(f"kalshi-{series.lower()}", ticker, value, opened, now_ms))
    return out


def collect_kalshi(fetch: Fetch, clock: Clock, series_list: Sequence[str]) -> list[alt.Observation]:
    out: list[alt.Observation] = []
    for series in series_list:
        payload = fetch(
            "https://api.elections.kalshi.com/trade-api/v2/markets",
            {"series_ticker": series, "status": "open", "limit": "1000"},
        )
        out.extend(parse_kalshi(payload, series, clock()))
    return out


# --- GDELT ------------------------------------------------------------------


def parse_gdelt(payload: Any, name: str, metric: str, now_ms: int) -> list[alt.Observation]:
    buckets: dict[int, list[float]] = {}
    for series in payload.get("timeline", []):
        for point in series.get("data", []):
            value = _number(point.get("value"))
            if value is None:
                continue
            stamp = datetime.strptime(point["date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            hour = int(stamp.timestamp() * 1000) // HOUR_MS * HOUR_MS
            buckets.setdefault(hour, []).append(value)
    out = []
    for hour, values in sorted(buckets.items()):
        if hour + HOUR_MS > now_ms - GDELT_SETTLE_MS:  # late articles still arriving
            continue
        out.append(
            _observation(
                source=f"gdelt-{name}",
                family="news",
                metric=metric,
                entity="",
                value=round(sum(values) / len(values), 4),
                event_time=hour,
                available=now_ms,
                ingested_at=now_ms,
                mode="first_seen",
                aggregation="mean",
                max_age_ms=DAY_MS,
            )
        )
    return out


def collect_gdelt(
    fetch: Fetch, clock: Clock, queries: Mapping[str, str], pause: Callable[[float], None]
) -> list[alt.Observation]:
    out: list[alt.Observation] = []
    for name, query in queries.items():
        for mode, metric in (("timelinetone", "news_tone"), ("timelinevol", "news_volume_share")):
            params = {"query": query, "mode": mode, "format": "json", "timespan": "1d"}
            for attempt in range(GDELT_ATTEMPTS):
                # The API asks for one request per five seconds and answers a
                # faster caller with HTTP 429 or a plain-text notice.
                pause(GDELT_PAUSE_SECONDS * (attempt + 1))
                try:
                    payload = fetch("https://api.gdeltproject.org/api/v2/doc/doc", params)
                    break
                except (urllib.error.HTTPError, ValueError) as error:
                    throttled = not isinstance(error, urllib.error.HTTPError) or error.code == 429
                    if not throttled or attempt == GDELT_ATTEMPTS - 1:
                        raise
            out.extend(parse_gdelt(payload, name, metric, clock()))
    return out


# --- FRED vintages ----------------------------------------------------------


def parse_fred(payload: Any, series: str, now_ms: int) -> list[alt.Observation]:
    """One row per release that moves the series forward.

    Panels take the most recently available row of a metric as its level. A
    vintage that corrects a date older than the newest date already released
    would then replace the current level with an old one, so such corrections
    are not stored; a revision of the newest date is.
    """
    parsed = []
    for row in payload.get("observations", []):
        value = _number(row.get("value"))  # "." marks a missing observation
        if value is None:
            continue
        parsed.append((alt._timestamp_ms(row["realtime_start"]), alt._timestamp_ms(row["date"]), value, row))
    out = []
    newest_event = -1
    for vintage, event, value, row in sorted(parsed, key=lambda item: item[:2]):
        if event < newest_event:
            continue
        newest_event = event
        out.append(
            _observation(
                source="fred",
                family="macro",
                metric=series.lower(),
                entity="",
                value=value,
                event_time=event,
                available=max(event, vintage) + DAY_MS,
                ingested_at=now_ms,
                mode="explicit",
                revision=str(row["realtime_start"]),
                max_age_ms=14 * DAY_MS,
            )
        )
    return out


def collect_fred(
    fetch: Fetch, clock: Clock, series_list: Sequence[str], api_key: str, backfill_days: int
) -> list[alt.Observation]:
    start = _utc_day(clock() - max(60, backfill_days) * DAY_MS)
    out: list[alt.Observation] = []
    for series in series_list:
        payload = fetch(
            "https://api.stlouisfed.org/fred/series/observations",
            {
                "series_id": series,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start,
                "realtime_start": start,
                "realtime_end": "9999-12-31",
            },
        )
        out.extend(parse_fred(payload, series, clock()))
    return out


# --- Run --------------------------------------------------------------------


def _env_list(name: str, default: Sequence[str]) -> tuple[str, ...]:
    raw = os.environ.get(name, "").replace(",", " ").split()
    return tuple(raw) if raw else tuple(default)


def _fred_key() -> str:
    key = os.environ.get("TRADER_FRED_API_KEY", "").strip()
    env_file = ROOT_DIR / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "TRADER_FRED_API_KEY":
                key = value.strip().strip("'\"")
    return key


def drop_conflicts(cache_path: Path, incoming: Iterable[alt.Observation]) -> tuple[list[alt.Observation], int]:
    """Keep the cached row when an explicit release is re-fetched with another value.

    ``merge_cache`` refuses the whole batch on such a conflict; one provider
    correction must not cost every other source its hour.
    """
    cached = {row.key(): row.payload_key() for row in alt.read_cache(cache_path) if row.availabilityMode == "explicit"}
    kept, conflicts = [], 0
    for row in incoming:
        previous = cached.get(row.key()) if row.availabilityMode == "explicit" else None
        if previous is not None and previous != row.payload_key():
            conflicts += 1
            continue
        kept.append(row)
    return kept, conflicts


def run(
    cache_path: Path,
    *,
    sources: Sequence[str] = SOURCES,
    backfill_days: int = 0,
    fetch: Fetch = http_json,
    now_ms: int | None = None,
    pause: Callable[[float], None] = time.sleep,
    fred_key: str | None = None,
) -> dict[str, Any]:
    # First-seen availability is read after each response arrives, never from
    # the start of the run: a run that crosses a bar close must not date rows
    # fetched after the close before it.
    clock: Clock = (lambda: round(time.time() * 1000)) if now_ms is None else (lambda: now_ms)
    key = _fred_key() if fred_key is None else fred_key
    jobs: dict[str, Callable[[], list[alt.Observation]]] = {
        "deribit": lambda: collect_deribit(
            fetch, clock, _env_list("TRADER_SENTIMENT_DERIBIT_CURRENCIES", DEFAULT_DERIBIT_CURRENCIES), backfill_days
        ),
        "polymarket": lambda: collect_polymarket(
            fetch, clock, _env_list("TRADER_SENTIMENT_POLYMARKET_TAGS", DEFAULT_POLYMARKET_TAGS)
        ),
        "kalshi": lambda: collect_kalshi(fetch, clock, _env_list("TRADER_SENTIMENT_KALSHI_SERIES", DEFAULT_KALSHI_SERIES)),
        "gdelt": lambda: collect_gdelt(fetch, clock, DEFAULT_GDELT_QUERIES, pause),
        "fred": lambda: collect_fred(
            fetch, clock, _env_list("TRADER_SENTIMENT_FRED_SERIES", DEFAULT_FRED_SERIES), key, backfill_days
        ),
    }
    incoming: list[alt.Observation] = []
    results = []
    for name in sources:
        if name == "fred" and not key:
            results.append({"source": name, "status": "skipped", "rows": 0, "error": "TRADER_FRED_API_KEY is not set"})
            continue
        try:
            rows = jobs[name]()
            incoming.extend(rows)
            results.append({"source": name, "status": "ok", "rows": len(rows), "error": None})
        except Exception as error:  # one provider failing must not stop the others
            message = alt._safe_error(error) if isinstance(error, (urllib.error.URLError, ValueError)) else type(error).__name__
            results.append({"source": name, "status": "error", "rows": 0, "error": message})
    incoming, conflicts = drop_conflicts(cache_path, incoming)
    before = len(alt.read_cache(cache_path))
    total = alt.merge_cache(cache_path, incoming) if incoming else before
    failed = sum(result["status"] == "error" for result in results)
    return {
        "schemaVersion": 1,
        "finishedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "state": "ok" if failed == 0 else "degraded",
        "cache": str(cache_path),
        "cacheRows": total,
        "newRows": total - before,
        "explicitConflictsDropped": conflicts,
        "failedSources": failed,
        "sources": results,
    }


def write_status(cache_path: Path, status: Mapping[str, Any]) -> Path:
    state_dir = cache_path.parent / ".collector"
    state_dir.mkdir(parents=True, exist_ok=True)
    target = state_dir / STATUS_NAME
    descriptor, temporary = tempfile.mkstemp(dir=state_dir, prefix=f".{STATUS_NAME}.", suffix=".tmp")
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, target)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=os.environ.get("TRADER_SENTIMENT_CACHE", str(DEFAULT_CACHE)))
    parser.add_argument("--sources", default=",".join(SOURCES), help="comma-separated subset of: " + ", ".join(SOURCES))
    parser.add_argument(
        "--backfill-days", type=int, default=0, help="also load this many days of DVOL candles and FRED vintages"
    )
    args = parser.parse_args(argv)
    chosen = tuple(name for name in args.sources.replace(",", " ").split())
    unknown = sorted(set(chosen) - set(SOURCES))
    if unknown or not chosen or not 0 <= args.backfill_days <= 3650:
        parser.error(f"unknown sources {unknown}" if unknown else "invalid --sources or --backfill-days")
    cache_path = Path(args.cache).expanduser().resolve()
    status = run(cache_path, sources=chosen, backfill_days=args.backfill_days)
    write_status(cache_path, status)
    print(json.dumps(status, sort_keys=True))
    return 0 if status["failedSources"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
