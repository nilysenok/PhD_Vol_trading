"""One-off recovery of line-wrapped Updated fields. Keep distinct response hashes."""
from pathlib import Path
from datetime import date
import csv
import requests
from audit import COLS, DEST, fetch


def main():
    with DEST.open() as fp:
        rows = list(csv.DictReader(fp))
    with requests.Session() as client:
        for old in rows:
            if old["http"] == "200" and not old["updated"]:
                new = fetch(client, date.fromisoformat(old["key"]))
                if new["sha256"] != old["sha256"]:
                    with Path("initial.csv").open("x") as archive:
                        writer = csv.DictWriter(archive, fieldnames=COLS, lineterminator="\n")
                        writer.writeheader()
                        writer.writerow(old)
                    print("Changed checksum, keep both versions", old["key"])
                    old.clear()
                    old.update(new)
                    continue
                if new["updated"]:
                    print("Wrapped date", old["key"], new["updated"])
                    old["updated"] = new["updated"]
    with DEST.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=COLS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x: x["key"], reverse=True))


if __name__ == "__main__":
    main()
