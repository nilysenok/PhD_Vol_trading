"""S08-Ma. Exact same static bytes as S08-M. Seasonal covers only."""
import re
import hashlib
from pathlib import Path
import requests
import pymupdf
import audit
from summarize import rows, wti
from context import inspect_pages


def seasonal(slot,t):
    choices = {"2015-04":("April","Summer"),"2015-10":("October","Winter")}
    month, season = choices[slot]
    return (month+" 2015" in t[:300] and re.search(
            rf"short[- ]*term energy and {season} fuels outlook\s*\(STEO\)", t[:300],re.I) is not None)


def main():
    expected="7b1504fe4395ead57a5a7ee0770b58ec24b96a32"
    b=Path("ADD_SEASONAL.md").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==expected
    docs=[r for r in rows("documents.csv") if r["state"]=="uncertain_title"]
    assert [r["slot"] for r in docs]==["2015-04","2015-10"]
    done={r["slot"]:r for r in rows("seasonal_documents.csv")} if Path("seasonal_documents.csv").exists() else {}
    finished={r["slot"] for r in rows("seasonal_windows.csv")} if Path("seasonal_windows.csv").exists() else set()
    if Path("seasonal_requests.csv").exists():
        assert set(done)=={r["slot"] for r in rows("seasonal_requests.csv") if r["http"]=="200"}
        assert all(r["http"]=="200" for r in rows("seasonal_requests.csv"))
    df,dw=audit.output("seasonal_documents.csv",audit.DOC)
    lf,lw=audit.output("seasonal_requests.csv",audit.LOG)
    ef,ew=audit.output("seasonal_candidates.csv",audit.EV)
    wf,ww=audit.output("seasonal_windows.csv","slot state window_end page status creation_days modification_days".split())
    with df,lf,ef,wf,requests.Session() as session:
        for old in docs:
            slot,url=old["slot"],old["source"]
            assert url==next(audit.names(slot))
            if slot in finished:
                continue
            if slot in done:
                info=done[slot]
                assert info["sha256"]==old["sha256"]
                events=rows("seasonal_candidates.csv")
            else:
                audit.time.sleep(.7)
                r=session.get(url,allow_redirects=False,timeout=25)
                lw.writerow(dict(slot=slot,url=url,attempt=1,http=r.status_code))
                if r.status_code!=200 or hashlib.sha256(r.content).hexdigest()!=old["sha256"]:
                    raise RuntimeError("unverified")
                audit.cover=seasonal
                info,events=audit.inspect(slot,r.content,old["sha256"])
                dw.writerow(dict(slot=slot,source=url,**info))
                assert info["state"]=="document"
                ew.writerows(events)
                inspect_pages(r.content,slot,set())
            end,pg,quality=wti(slot,events)
            def lag(name):
                return (audit.timestamp(info[name]).date()-audit.date.fromisoformat(end)).days if end else ""
            ww.writerow(dict(slot=slot,state="document",window_end=end,page=pg,status=quality,
                             creation_days=lag("created"),modification_days=lag("modified")))


if __name__=="__main__":
    main()
