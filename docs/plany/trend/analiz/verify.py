"""Offline checks for T-010. No data service, market reader, model or order calls."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise ValueError(label)


def rows(name):
    with (ROOT / "evidence" / (name + ".csv")).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def report(name):
    return json.loads((ROOT / "evidence" / (name + ".json")).read_text())


for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    digest, path = line.split("  ", 1)
    check(sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)

for path in ROOT.glob("*.md"):
    text = path.read_text()
    for part in text.split("```")[1::2]:
        check(max(map(len, part.splitlines()), default=0) <= 60, path)
    for link in re.findall(r"\]\(([^)#]+)\)", text):
        if not link.startswith("../"):
            check((ROOT / link).exists(), link)

check([int(r["round"]) for r in rows("rounds")] == list(range(1, 51)), "rounds")
check(sum(int(r["rows"]) for r in rows("rounds")) == 2693, "counts")
check(len(rows("transfers")) == 262, "transfers")
check(len({r["num"] for r in rows("base_rejection_reasons")}) == 462, "base")
check(len({r["num"] for r in rows("selection_rejection_reasons")}) == 232, "selection")
gates = rows("all131_MAIN_both_scales")
check(len(gates) == 262, "openings")
check([(r["opening"], r["basis"]) for r in gates if r["all8"] == "True"]
      == [("131", "calendar_original_WR")], "primary")
check(len(rows("wr128_131_by_ticker")) == 17, "tickers")
peer = report("independent_comparison")
check(peer["comparisons"] == 3818 and peer["max_absolute_error"] < 1e-10, "trade audit")
final = report("E_FINAL")
for key, name in [("actual_E_result", "independent_trades"), ("actual_C_comparison", "independent_comparison"), ("profile", "E_PROFILE")]:
    check(final[key]["sha256"] == sha256((ROOT / "evidence" / (name + ".json")).read_bytes()).hexdigest(), name)
check(peer["E_result"] == final["actual_E_result"], "E result")
for name, digest in peer["C_artifacts"].items():
    check(sha256((ROOT / "evidence" / name).read_bytes()).hexdigest() == digest, name)
for name, n in [("S3h", 115), ("S4_131", 211)]:
    result = report("SUMMARY")[name]["completed_primary"]
    audit = report("independent_trades")["completed_only"][name]
    check(n == result["count"] == audit["completed_fully_inside"], name)
    check(result["top_count"] == len(rows(name + "_TOP5_COMPLETED")), "top")
    check(abs(result["top_share_positive_net"] - audit["top5_share_positive_net_gains"])
          < 1e-10, name)
with ZipFile(ROOT / "S3_S4.xlsx") as book:
    check(book.testzip() is None, "workbook CRC")
    for idx, n in enumerate([2096,50,2693,262,68,16,17,118,218], start=2):
        tab = ET.fromstring(book.read(f"xl/worksheets/sheet{idx}.xml"))
        check(len(tab.findall(".//{*}row")) == n + 3, idx)
        check(tab.find("{*}autoFilter") is not None, idx)
print("PASS T-010: 50 rounds, 2693 candidates, 131 openings, 3818 trade checks, 9 tables")
