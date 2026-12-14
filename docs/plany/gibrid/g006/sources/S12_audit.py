"""S12, availability and provenance only. No market data values retained."""
import calendar
import csv
import hashlib
from pathlib import Path
import re
import sys
import time
import unittest
import requests
import pymupdf

MONTHS = (2, 5, 8, 11)
SLOTS = [f"{y}-{m:02}" for y in range(2014,2020) for m in MONTHS]
BASE = "https://www.bankofengland.co.uk/-/media/boe/files/"
NAMES = ("inflation-report", "monetary-policy-report")
OPTION = re.compile(r"implied volatilit|volatilit\w* implied|option[- ]implied|risk[- ]reversal|risk[- ]neutral|skew|volatility smile|sterling options?|\bgbp\b|probability densit|implied distribution|implied by (?:the prices of )?(?:currency |sterling )?options?", re.I)
FX = re.compile(r"sterling|pound|exchange rate|currency|currencies|foreign exchange|\bgbp\b",re.I)
DATE = r"\b[0-3]?\d\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+20\d\d\b"
DATING = re.compile(r"(?:finalis|approv|cut[- ]?off|complet|correct|reissu|republish|authoris|update|amend|publish|release)\w*",re.I)
DOCS = "slot outcome url sha256 pages empty created modified cover_title candidates fx_candidates approved public correction".split()
LOG = "slot url attempt http".split()


def plan(slot):
    if slot not in SLOTS:
        raise ValueError(slot)
    y, m = slot.split("-")
    mon = calendar.month_name[int(m)].lower()
    title = NAMES[int(slot=="2019-11")]
    directory = BASE+title+"/"+y+"/"
    f = mon+"-"+y+".pdf"
    short, nested = directory+f, directory+mon+"/"+title+"-"+f
    return ([short,nested] if slot<"2017-11" else [nested,short])+[directory+title+"-"+f]


def norm(t):
    t = t.replace("\xad","").translate(str.maketrans("−‐‑‒–—","------"))
    return " ".join(re.sub(r"-\s*\n\s*","-",t).split())


def cover(slot, t):
    y,m=slot.split("-")
    title=NAMES[int(slot=="2019-11")].replace("-"," ")
    reg=rf"\b{title}\s*{calendar.month_name[int(m)]}\s*{y}\b"
    return re.search(reg,norm(t),re.I) is not None


def terms(t):
    return [t[max(0,hit.start()-155):hit.end()+155] for hit in OPTION.finditer(t)]


def read_doc(slot, content):
    digest=hashlib.sha256(content).hexdigest()
    info=dict(sha256=digest)
    with pymupdf.open(stream=content,filetype="pdf") as doc:
        pages=[norm(doc[i].get_text()) for i in range(min(3,len(doc)))]
        matched=[i+1 for i,t in enumerate(pages) if cover(slot,t)]
        if not matched:
            print("TITLE",slot, [re.sub(r"\d+","",t[:75]) for t in pages],flush=True)
            return dict(info,outcome="uncertain")
        info.update(outcome="document",pages=len(doc),created=doc.metadata.get("creationDate"),
                    modified=doc.metadata.get("modDate"),cover_title=matched[0])
        found={k:[] for k in ("empty","candidates","fx_candidates","approved","public","correction")}
        for i,p in enumerate(doc):
            t=norm(p.get_text())
            hits=terms(t)
            if not t:
                found["empty"].append(i+1)
            if hits:
                found["candidates"].append(i+1)
            if any(FX.search(h) for h in hits):
                found["fx_candidates"].append(i+1)
                tags=[]
                for h in hits:
                    if FX.search(h):
                        tags.append(" ".join(set(x.lower() for x in re.findall(
                            r"\b(?:sterling|currency|exchange rate|euro|US dollar|implied volatilit\w*|risk[- ]reversal\w*|skew\w*|one-month|three-month|six-month|twelve-month|VIX|probability densit\w*|oil|options?)\b",h,re.I))))
                print("FX",slot,i+1," ".join(sorted(set(" ".join(tags).split()))),flush=True)
            for hit in DATING.finditer(t):
                fragment=t[max(0,hit.start()-95):hit.end()+140]
                w=hit.group().lower()
                if re.match("correct|reissu|republish|amend",w):
                    field="correction"
                elif re.match("publish|release",w):
                    field="public"
                else:
                    field="approved"
                if field=="correction" or re.search(DATE,fragment,re.I):
                    found[field].append(i+1)
                    if re.search(r"report|committee|mpc|press|publishe|finalis|corrected",fragment,re.I):
                        print("DATE",slot,i+1,w,re.findall(DATE,fragment,re.I),
                              re.sub(r"\d+","",fragment)[35:156],flush=True)
        for k,nums in found.items():
            info[k]="|".join(map(str,sorted(set(nums))))
    return info


def fetch(slot,client,log):
    for url in plan(slot):
        for attempt in (1,2):
            time.sleep(.8 if attempt==1 else 5)
            try:
                r=client.get(url,timeout=24,allow_redirects=False)
                code=r.status_code
            except requests.exceptions.SSLError:
                code="TLS"
            except requests.RequestException:
                code="network"
            log.writerow(dict(slot=slot,url=url,attempt=attempt,http=code))
            if code in {401,403,429,"TLS"}:
                return dict(outcome="denied",url=url)
            if code in {404,410}:
                break
            if code==200 and r.content.startswith(b"%PDF"):
                return dict(url=url,**read_doc(slot,r.content))
            if code!="network" and code<500 or attempt==2:
                return dict(outcome="technical",url=url)
    return dict(outcome="missing",url=url)


def main():
    card=Path("S12_CARD.md").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(card)).encode()+b"\0"+card).hexdigest()=="0daee04729fb93efa6e253a75b9e5a0a6508fbcc"
    with open("S12_inventory.csv","x") as f,open("S12_requests.csv","x") as g,requests.Session() as client:
        docs=csv.DictWriter(f,fieldnames=DOCS,lineterminator="\n")
        log=csv.DictWriter(g,fieldnames=LOG,lineterminator="\n")
        docs.writeheader()
        log.writeheader()
        stop=False
        for slot in SLOTS:
            info=fetch(slot,client,log) if not stop else dict(outcome="not_checked")
            stop=stop or info["outcome"]=="denied"
            docs.writerow(dict(slot=slot,**info))
            f.flush()
            g.flush()
            print("DOC",slot,info["outcome"],flush=True)


class Test(unittest.TestCase):
    def test_dates(self):
        for slot in ("2014-03","2019-12","2020-02","2013-11"):
            self.assertRaises(ValueError,plan,slot)
        for slot in SLOTS:
            self.assertTrue(all(u.startswith(BASE) and slot[:4] in u and u.endswith(".pdf") for u in plan(slot)))

    def test_title(self):
        self.assertTrue(cover("2014-02","Inflation Report\nFebruary 2014"))
        self.assertFalse(cover("2014-02","Inflation Report February 2015"))
        self.assertTrue(cover("2019-11","Monetary Policy Report November 2019"))

    def test_context(self):
        self.assertTrue(FX.search(terms(norm("Risk reVerSals\nfor sterling"))[0]))
        self.assertFalse(FX.search(terms("Implied volatility of equity prices")[0]))
        self.assertTrue(terms(norm("option-\nimplied volatility")))


if __name__=="__main__":
    if "--fetch" in sys.argv:
        main()
    else:
        unittest.main()
