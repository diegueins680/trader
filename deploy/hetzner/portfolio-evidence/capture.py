"""Run the registered collector and archive its exact receipt on Hetzner."""
import base64
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
STATE = Path("/var/lib/trader-portfolio-evidence")
DAY = 86400000


def put(url, data):
    headers = {"Content-MD5": base64.b64encode(hashlib.md5(data).digest()).decode()}
    with urlopen(Request(url, data=data, headers=headers, method="PUT"), timeout=10) as res:
        version = res.headers.get("x-amz-version-id")
        if not version or version == "null":
            raise ValueError("archive did not return a version")
        return version


def main():
    binary = ROOT / "portfolio-risk-v1"
    manifest = json.loads((ROOT / "build.json").read_bytes())
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("installed file digest differs from build manifest")
    urls = json.loads((Path(os.environ["CREDENTIALS_DIRECTORY"]) / "upload-map").read_bytes())
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    if sys.argv[1:] == ["--preflight"]:
        boundary = (int(time.time()*1000) // DAY) * DAY
        symbols = ["AAVEUSDT"]
        sample = {"symbols": symbols, "requestBp": [1111], "decisionMs": boundary+60000,
                  "rows": [{"endMs": boundary-(59-i)*DAY, "availableMs": boundary+60000,
                            "returnsPpm": [(-1)**i*1000]} for i in range(60)]}
        output = json.loads(subprocess.check_output([binary], input=json.dumps(sample).encode(), timeout=8))
        if set(output) != {"diagonal", "shrunk"}:
            raise ValueError("unexpected preflight result")
        # Verify public market-data access from this host before arming the timer.
        with urlopen("https://fapi.binance.com/fapi/v1/time", timeout=8) as res:
            if abs(json.load(res)["serverTime"]-time.time()*1000)>5000:
                raise ValueError("host clock outside five-second preflight tolerance")
        data = json.dumps({"type":"synthetic-preflight","build":manifest,"result":output}).encode()
        version = put(urls["preflight"], data)
        with urlopen(urls["verify"], timeout=10) as res:
            if (res.headers.get("x-amz-version-id") != version or res.read() != data
                or res.headers.get("x-amz-object-lock-mode") != "COMPLIANCE"
                or dt.datetime.fromisoformat(res.headers["x-amz-object-lock-retain-until-date"].replace("Z","+00:00"))
                < parsedate_to_datetime(res.headers["Last-Modified"])+dt.timedelta(days=89)):
                raise ValueError("preflight readback or retention failed")
        print("Synthetic preflight verified, immutable version", version)
    elif not sys.argv[1:]:
        url = urls["days"][today]
        subprocess.run([sys.executable, ROOT / "collector.py", "--archive", STATE,
                        "--binary", binary], check=True, timeout=225)
        data = (STATE / (today+".json")).read_bytes()
        reservation, receipt = map(json.loads, data.splitlines())
        if (reservation["status"] != "reserved" or receipt["status"] != "complete"
            or receipt["binarySha256"] != manifest["sha256"][binary.name]):
            raise ValueError("incomplete or unbound receipt")
        version = put(url, data)
        print("Uploaded", today, "version", version)
    else:
        raise ValueError("unexpected arguments")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Presigned URL query strings must never enter the journal.
        sys.exit("Capture failed: "+type(exc).__name__+
                 (" HTTP "+str(exc.code) if isinstance(exc, HTTPError) else ""))
