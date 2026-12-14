"""Offline cross-file checks. S08-M and S08-Ma."""
from collections import Counter
import csv
from datetime import date
import audit
from summarize import rows, wti


def index(name):
    data=rows(name)
    byslot={r["slot"]:r for r in data}
    assert len(data)==len(byslot)
    return byslot


def main():
    docs=index("documents.csv")
    cases=index("seasonal_documents.csv")
    slots=[f"{y}-{m:02}" for y in range(2014,2020) for m in range(1,13)]
    assert list(docs)==slots
    assert {k for k in docs if docs[k]["state"]=="uncertain_title"}==set(cases)
    assert len(cases)==2
    for k in cases:
        assert cases[k]["sha256"]==docs[k]["sha256"]
    checks=index("context_check.csv")
    assert set(checks)==set(docs)
    assert all(r["http"]=="200" and r["sha_match"]=="1" for r in checks.values())
    for prefix,data in [("",docs),("seasonal_",cases)]:
        req=index(prefix+"requests.csv")
        assert set(req)==set(data)
        for k,r in data.items():
            assert req[k]["url"]==r["source"]==next(audit.names(k)) and req[k]["http"]=="200"
    combined={**docs,**cases}
    windows={**index("windows.csv"),**index("seasonal_windows.csv")}
    ev=rows("candidates.csv")+rows("seasonal_candidates.csv")
    assert set(combined)==set(windows)==set(slots)
    for k,doc in combined.items():
        assert doc["state"]=="document" and not doc["empty"]
        win=windows[k]
        reported=wti(k,ev)
        assert reported==(win["window_end"],win["page"],win["status"])
        if win["window_end"]:
            d=date.fromisoformat(win["window_end"])
            for tag,field in [("creation_days","created"), ("modification_days","modified")]:
                assert int(win[tag])==(audit.timestamp(doc[field]).date()-d).days
        for p in win["page"].split("|"):
            if p:
                assert 1<=int(p)<=int(doc["pages"])
    for r in rows("evidence.csv"):
        k=r["slot"]
        assert k in combined and 1<=int(r["page"])<=int(combined[k]["pages"])
    print("pages",sum(int(x["pages"]) for x in combined.values()))
    print("end date",Counter(r["status"] for r in windows.values()))
    print("evidence",Counter(r["kind"] for r in rows("evidence.csv")))
    print("versions",len({r["sha256"] for r in combined.values()}))


if __name__=="__main__":
    main()
