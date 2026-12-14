"""Offline screening. Review evidence.csv before treating dates as attributed."""
from datetime import date
import calendar
import csv
from collections import Counter
import re
from pathlib import Path
import audit


def rows(name):
    with open(name) as fp:
        return list(csv.DictReader(fp))


def as_date(slot,s):
    month = next(j for j in range(1,13) if calendar.month_abbr[j] == s[:3])
    year = int(s[-4:]) if "," in s else int(slot[:4])
    if "," not in s and int(slot[-2:])!=month:
        return None
    return date(year,month,int(re.search(r"\d+",s).group()))


def wti(slot, rows):
    bydate = {}
    for r in rows:
        if r["slot"] != slot or r["kind"]!="window" or r["evidence"]!="oil_option":
            continue
        d=as_date(slot,r["dates"])
        if d is None:
            return "", "", "ambiguous"
        bydate.setdefault(d,[]).append(r)
    if not bydate:
        return "", "", "not_found"
    if len(bydate)>1:
        return "", "", "ambiguous"
    d, refs = next(iter(bydate.items()))
    direct = [r for r in refs if "," in r["dates"]]
    return d.isoformat(), "|".join(str(r["page"]) for r in direct or refs), "explicit" if direct else "year_inferred"


def main():
    docs=rows("documents.csv")
    logs=rows("requests.csv")
    ev=rows("candidates.csv")
    slots=[f"{y}-{m:02}" for y in range(2014,2020) for m in range(1,13)]
    assert [r["slot"] for r in docs]==slots
    assert all(r["url"] in audit.names(r["slot"]) for r in logs)
    assert len({r["sha256"] for r in docs if r["sha256"]})==sum(bool(r["sha256"]) for r in docs)
    print("known hashes",Counter(r["prior"] for r in docs))
    print("empty", [(r["slot"],r["empty"]) for r in docs if r["empty"]])
    print("ordering", Counter(r["order"] for r in docs))
    out=[]
    for r in docs:
        slot=r["slot"]
        if r["state"]!="unverified":
            assert any(row["slot"]==slot and row["url"]==r["source"] for row in logs)
        end,page,quality=wti(slot,ev)
        if quality!="explicit":
            print(slot,quality)
        diffs=[]
        for k in ("created","modified"):
            t=audit.timestamp(r[k])
            diffs.append((t.date()-date.fromisoformat(end)).days if end and t else "")
        out.append([slot,r["state"],end,page,quality,*diffs])
    with open("windows.csv","w") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow("slot state window_end page status creation_days modification_days".split())
        writer.writerows(out)
    for y in range(2014,2020):
        group=[r for r in out if r[0].startswith(str(y))]
        print(y,Counter(r[1] for r in group),Counter(r[4] for r in group))
    for k in (5,6):
        vals=[r[k] for r in out if r[k]!=""]
        print("technical",k,len(vals),min(vals),max(vals))


if __name__=="__main__":
    main()
