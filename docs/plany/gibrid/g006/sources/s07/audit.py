"""CFTC calendar metadata only. Python 3.9+, requests. Run in this directory."""
import csv
import hashlib
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
import requests

START, END = date(2014, 1, 1), date(2019, 12, 24)
EXCEPTIONS = {
    date(2019, 12, 30): date(2019, 12, 24),
    date(2014, 12, 6): date(2014, 12, 2),
}
DEST = Path("documents.csv")
COLS = "key http sha256 report previous updated ruble code unit open_interest spreads source".split()


def single(text, pattern, fmt):
    values = set(re.findall(pattern, text, re.I))
    if len(values) != 1:
        return ""
    return datetime.strptime(values.pop(), fmt).date().isoformat()


def fetch(client, day, *, long_form=False, financial=False):
    if financial and (long_form or day in EXCEPTIONS):
        raise ValueError(day)
    if not (START <= day <= END or (day in EXCEPTIONS and not long_form)):
        raise ValueError(day)
    url = ("https://www.cftc.gov/sites/default/files/files/dea/cotarchives/"
           f"{day.year}/futures/deacmesf{day:%m%d%y}.htm")
    if long_form:
        url = url.replace("deacmesf", "deacmelf")
    if financial:
        url = url.replace("deacmesf", "financial_lf")
    item = dict(key=day.isoformat(), source=url)
    time.sleep(0.55)
    try:
        rsp = client.get(url, timeout=14, allow_redirects=False)
    except requests.exceptions.SSLError:
        raise
    except (requests.Timeout, requests.ConnectionError) as err:
        return dict(item, http=type(err).__name__)
    item.update(http=rsp.status_code)
    if rsp.status_code in {403, 401, 429}:
        raise RuntimeError(f"Restricted {day} {rsp.status_code}")
    if rsp.status_code != 200:
        return item
    text = rsp.content.decode("latin-1")
    item.update(sha256=hashlib.sha256(rsp.content).hexdigest(),
                report=single(text, r"FUTURES ONLY POSITIONS AS OF\s+(\d+/\d+/\d+)", "%m/%d/%y"),
                previous=single(text, r"CHANGES FROM\s+(\d+/\d+/\d+)", "%m/%d/%y"),
                updated=single(text, r"Updated\s+([A-Za-z]+\s+\d+,\s+20\d\d)", "%B %d, %Y"))
    if long_form:
        fmt = "%B %d, %Y"
        pattern = r"\s*([A-Za-z]+\s+\d+, 20\d\d)"
        item.update(report=single(text, "Commitments of Traders - Futures Only," + pattern, fmt),
                    previous=single(text, "Changes in Commitments from:" + pattern, fmt))
    if financial:
        pattern = r"\s*([A-Za-z]+\s+\d+, 20\d\d)"
        fmt = "%B %d, %Y"
        item.update(report=single(text, "Futures Only Positions as of" + pattern, fmt),
                    previous=single(text, "Changes from:" + pattern, fmt))
    hit = re.search(r"RUSSIAN RUBLE - CHICAGO MERCANTILE EXCHANGE\s*Code-(\d+)", text, re.I)
    sec = text[hit.end():].split("CHANGES FROM")[0][:1100] if hit else ""
    item.update(ruble=int(bool(hit)), code=hit.group(1) if hit else "",
                unit=int("RUB 2,500,000" in sec), open_interest=int("OPEN INTEREST:" in sec),
                spreads=int("SPREAD" in sec))
    if long_form:
        for field in ("unit", "open_interest", "spreads"):
            item.pop(field)
    if day in EXCEPTIONS:
        assert item["report"] == EXCEPTIONS[day].isoformat()
        assert "2014-01-01" <= item["updated"] <= "2019-12-31"
    if financial:
        body = re.search(r"RUSSIAN RUBLE - CHICAGO MERCANTILE EXCHANGE.{0,400}", text, re.S)
        item["ruble"] = int(bool(body))
        item["code"] = "089741" if body and "089741" in body.group() else ""
        for field in ("unit", "open_interest", "spreads"):
            item.pop(field)
    return item


def main():
    seen, plan = set(), {date(2018, 12, 24), date(2014, 12, 1), *EXCEPTIONS}
    day = date(2014, 1, 7)
    while day <= END:
        plan.add(day)
        day += timedelta(days=7)

    def register(row):
        seen.add(date.fromisoformat(row["key"]))
        if row.get("previous"):
            prev = date.fromisoformat(row["previous"])
            if START <= prev <= END:
                plan.add(prev)

    if DEST.exists():
        with DEST.open() as fp:
            for row in csv.DictReader(fp):
                register(row)
    with DEST.open("a") as out, requests.Session() as client:
        writer = csv.DictWriter(out, fieldnames=COLS, lineterminator="\n")
        if not seen:
            writer.writeheader()
        for check_monday in (False, True):
            if check_monday:
                with DEST.open() as fp:
                    old = list(csv.DictReader(fp))
                weeks = {date.fromisoformat(r["report"]).isocalendar()[:2]
                         for r in old if r["report"]}
                for row in old:
                    d = date.fromisoformat(row["key"])
                    missing = d.isocalendar()[:2] not in weeks
                    if row["http"] == "404" and d.weekday() == 1 and missing:
                        plan.add(d - timedelta(days=1))
            while plan - seen:
                item = fetch(client, max(plan - seen))
                register(item)
                writer.writerow(item)
                out.flush()
                if len(seen) % 25 == 0:
                    print(len(seen), item["key"], flush=True)


if __name__ == "__main__":
    main()
