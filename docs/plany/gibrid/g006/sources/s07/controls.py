"""Cross-check a few alternate dated CFTC editions. Run after chronology.py."""
import csv
from datetime import date
from pathlib import Path
import requests
from audit import COLS, fetch, EXCEPTIONS


def main():
    checks = {"2018-12-18", "2018-12-24"}
    missing = set()
    with Path("weeks.csv").open() as fp:
        prior = ""
        for row in csv.DictReader(fp):
            if "missing" in row["status"]:
                missing.add(row["slot"])
            if any(x in row["status"] for x in ("missing", "out_of_order", "scope")):
                checks.add(row["slot"])
            if "out_of_order" in row["status"] and prior:
                checks.update(prior.split("|"))
            prior = row["keys"]
            if row["report"] and row["report"] != row["keys"]:
                checks.update(row["keys"].split("|"))
    checks -= {d.isoformat() for d in EXCEPTIONS}
    write(checks, Path("controls.csv"), False)
    write(missing, Path("financial.csv"), True)


def write(checks, dest, financial):
    if dest.exists():
        with dest.open() as fp:
            checks -= {r["key"] for r in csv.DictReader(fp)}
    with dest.open("a") as out, requests.Session() as client:
        writer = csv.DictWriter(out, fieldnames=COLS, lineterminator="\n")
        if not out.tell():
            writer.writeheader()
        for key in sorted(checks):
            writer.writerow(fetch(client, date.fromisoformat(key), long_form=not financial, financial=financial))
            out.flush()


if __name__ == "__main__":
    main()
