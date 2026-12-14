"""Offline cross-check of the two frozen sets of results, no market reads."""
import hashlib
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / name).read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)

with tarfile.open(root / "train/SNAPSHOT.tar.gz") as archive:
    for entry in read("train/ROSTER.json")["files"]:
        digest = entry["sha256"]
        payload = archive.extractfile("objects/" + digest).read()
        check(hashlib.sha256(payload).hexdigest() == digest, entry["path"])

a = read("train/RESULT.json")
b = read("train/independent.json")
check(len(a["rows"]) == len(b["points"]) == 12, "TRAIN count")
fields = [("sharpe", "sharpe"), ("ret_calendar", "calendar_return"),
          ("dd", "dd"), ("wr_orig", "original17")]


def compare(x, y):
    for left, right in fields:
        check(abs(x[left] - y[right]) < 1e-12, left)


for row in a["rows"]:
    key = [row["family"], row["a"], "dv" if row["dv"] else "raw"]
    other, = [p for p in b["points"] if p["key"] == key]
    metrics = row["metrics"]
    compare(metrics, other["metrics"]["full"])
    for period, short in [("2015_2018", "h1"), ("2019_2021", "h2")]:
        compare(metrics["halves"][period], other["metrics"][short])
    check(metrics["eligible"] == other["eligible"], key)
    check(metrics["sharpe_next"] == other["metrics"]["next"]["sharpe"], key)
    check(abs(row["K_orig"] - other["K"]) < 1e-12, key)

p = read("opening131/RESULT.json")
d = read("independent/result.json")
check(p["candidate"] == d["candidate"] == a["selection"]["named"]["A"], "A2")
for strategy in ["S3", "S4"]:
    for k, j in [("main", "MAIN"), ("2022_2025", "2022_2025")]:
        compare(p["periods"][k][strategy], d[strategy]["primary_" + j])
        expected = 3 if k == "2022_2025" and strategy == "S3" else 4
        check(d["period_goals"][j][strategy]["passed"] == expected, k)
    compare(p["raw_diagnostic"][strategy], d["raw_paired_diagnostic"][strategy]["metrics"])
print("PASS TRAIN 12/12, 131 MAIN 8/8, 2022-2025 7/8, raw 8 metrics matched")

stats = read("supplement/RESULT.json")
sign = read("sign/RESULT.json")
for strategy in ["S3", "S4"]:
    for trial in sign["DSR_and_entries"][strategy]["DSR"]:
        method = "distinct_named_points_reference" if trial["distinct"] else "all_opening_rows"
        ref = stats["DSR"][strategy][method][str(trial["N"])]
        check(abs(trial["DSR"] - ref["dsr"]) < 1e-12, method)
    extra = stats["strategy_metrics"]["MAIN"][strategy]
    for year in [*extra["years"], "without2023"]:
        left = extra[year] if year == "without2023" else extra["years"][year]
        right = d[strategy][year] if year == "without2023" else d[strategy]["years"][year]
        check(abs(left["expo_mean17_pct"] - right["exposure"]) < 1e-12, year)
        if year == "2026":
            ref = p["periods"]["2026_diagnostic"][strategy]
            check(abs(left["ret_period_pct"] - ref["ret_period"]) < 1e-12, year)
        else:
            check(round(left["sharpe"], 3) == right["sharpe"], year)
            check(abs(left["ret_calendar_pct"] - right["return_calendar"]) < 1e-12, year)
print("PASS DSR, years, without 2023")
