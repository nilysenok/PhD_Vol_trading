"""Offline cross-check. Does not read market values. Run after audit.py."""
import csv
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path


def slots():
    t = date(2014, 1, 7)
    while t <= date(2019, 12, 24):
        yield t
        t += timedelta(days=7)


def schedule():
    # 7864-19. Use previous Friday as confirmed only for 2018-12-18.
    # After restart the dates are a derived Tue/Fri scenario until D+3.
    yield date(2018, 12, 18), "last_release", date(2018, 12, 21)
    yield date(2018, 12, 25), "restart_expected", date(2019, 2, 1)
    t = date(2019, 1, 1)
    d = date(2019, 2, 5)
    while d > t + timedelta(days=3):
        yield t, "catchup_scenario", d
        d += timedelta(days=3 if d.weekday() == 1 else 4)
        t += timedelta(days=7)
    yield t, "first_regular_scenario", d


def read():
    with Path("documents.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(set(r["key"] for r in rows)) == len(rows)
    byweek = defaultdict(list)
    keys = set()
    for r in rows:
        keys.add(r["key"])
        if r["http"] == "200":
            assert len(r["sha256"]) == 64
            if r["report"]:
                d = date.fromisoformat(r["report"])
                byweek[d + timedelta(days=1 - d.weekday())].append(r)
    print("HTTP", Counter(r["http"] for r in rows))
    for k in ("report", "previous", "updated", "ruble", "unit", "open_interest", "spreads"):
        bad = [r["key"] for r in rows if r["http"] == "200" and r[k] in {"", "0"}]
        if bad:
            print(k, bad)
    print("matches", Counter(len(byweek[d]) for d in slots()))
    print("missing URLs", [d.isoformat() for d in slots() if d.isoformat() not in keys])
    assert not set(byweek) - set(slots())
    return byweek


def write(byweek):
    targets = {t: (label, d) for t, label, d in schedule()}
    last = last_up = None
    years = defaultdict(Counter)
    dist = Counter()
    cols = ("slot keys report previous updated lag status timetable planned agreement").split()
    with Path("weeks.csv").open("w") as fp:
        out = csv.DictWriter(fp, fieldnames=cols, lineterminator="\n")
        out.writeheader()
        for t in slots():
            src = byweek[t]
            item = dict(slot=t, keys="|".join(s["key"] for s in src))
            flags = []
            y = years[t.year]
            y["slots"] += 1
            if not src:
                flags.append("missing")
            elif len(src) > 1:
                flags.append("duplicate")
            records = {(r["report"], r["previous"], r["updated"]) for r in src}
            last_seen, last_stamp = None, None
            if len(records) == 1:
                rep, prev, updated = records.pop()
                item.update(report=rep, previous=prev, updated=updated)
                y["with_report"] += 1
                last_seen = rep
                if last and prev != last:
                    flags.append("previous_conflict")
                if updated:
                    lag = (date.fromisoformat(updated) - date.fromisoformat(rep)).days
                    item["lag"] = lag
                    dist[lag] += 1
                    y["dated"] += 1
                    last_stamp = updated
                    if last_up and updated <= last_up:
                        flags.append("out_of_order")
                    if lag < 0:
                        flags.append("negative_lag")
                else:
                    flags.append("no_update")
                if any(r["code"] != "089741" or any(r[k] != "1" for k in
                       ("ruble", "unit", "open_interest", "spreads")) for r in src):
                    flags.append("scope")
            if t in targets:
                label, d = targets[t]
                agree = "unknown" if not last_stamp else str(d.isoformat() == last_stamp)
                item.update(timetable=label, planned=d, agreement=agree)
            last, last_up = last_seen, last_stamp
            for flag in flags:
                y[flag] += 1
            item["status"] = "|".join(flags) or "metadata_only"
            out.writerow(item)
    print("lag", sorted(dist.items()))
    for year in years:
        print(year, dict(years[year]))


if __name__ == "__main__":
    write(read())
