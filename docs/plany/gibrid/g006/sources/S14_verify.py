"""Validate the S14 local record only, without using the network."""
import csv
import hashlib
import json
from pathlib import Path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify():
    evidence=list(csv.DictReader(Path("S14_evidence.csv").read_text().splitlines()))
    assert [r["page"] for r in evidence]==["1","7","1","1"]
    assert len({r["url"] for r in evidence})==2
    assert all(r["url"].startswith("https://cdn.cboe.com/resources/") and
               "/2019/" in r["url"] and r["url"].endswith(".pdf") and r["fragment"] for r in evidence)
    initial=json.loads(Path("S14_pilot.json").read_text())
    assert initial==[dict(expiry_candidate="2019-01-16",
        url="https://cdn.cboe.com/api/global/us_futures/market_statistics/historical_data/VX/VX_2019-01-16.csv",
        http=403,status="stop_http")]
    print("Local only. 2 historical PDF references, 4 excerpts, 1 HTTP denial, 0 price files.")
    for path in ["S14_CARD.md","S14_pilot.py","S14_pilot.json","S14_evidence.csv"]:
        print(sha(path),path)

if __name__=="__main__":
    verify()
