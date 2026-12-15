"""Offline cross-check of the S14 records. Does not execute any source module."""
from pathlib import Path
import csv
from hashlib import sha256
import json

root = Path(__file__).resolve().parents[2] / "sources"
link = "https://cdn.cboe.com/resources/"
documents = {
    "CFE-2019-003": (link+"regulation/rule_filings/approved/2019/SR-CFE-2019-003.pdf", {1, 7}),
    "C2019010700": (link+"schedule_update/2019/CFE-Modified-Trading-Hours-for-MLK-Day-2019.pdf", {1}),
}
pilot = json.loads((root / "S14_pilot.json").read_text(encoding="utf-8"))
assert pilot == [dict(expiry_candidate="2019-01-16", http=403, status="stop_http",
    url="https://cdn.cboe.com/api/global/us_futures/market_statistics/historical_data/VX/VX_2019-01-16.csv")]
with (root / "S14_evidence.csv").open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
assert len(rows) == 4 and len(set(tuple(row.values()) for row in rows)) == 4
assert set(row["id"] for row in rows) == set(documents)
for doc, (url, pages) in documents.items():
    record = [row for row in rows if row["id"] == doc]
    assert {row["url"] for row in record} == {url}
    assert {int(row["page"]) for row in record} == pages
    assert all(row["fragment"].strip() for row in record)
print("Local inventory only. One HTTP 403 stop recorded. Four distinct references to two PDFs.")
for name in ("S14_CARD.md", "S14_pilot.py", "S14_pilot.json", "S14_evidence.csv", "S14.md"):
    print(sha256((root / name).read_bytes()).hexdigest(), name)
