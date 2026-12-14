"""Read-only manual evidence inspection after SHA checks. Do not retain source text."""
import re
import csv
from collections import Counter
import requests
import pymupdf
import audit

WITNESS = re.compile(r"(?:\b(?:releas|publish|issu|post|updat|correct|amend|errat|original|supersed|replac)\w*|\brevis\w*|\bchang\w*)", re.I)


def inspect_pages(data, slot, seen):
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pages = [audit.norm(page.get_text()) for page in doc]
    for i, t in enumerate(pages):
        left = (pages[i-1][-200:] if i else "") + " "
        right = " " + (pages[i+1][:200] if i+1 < len(pages) else "")
        block = left + t + right
        def scope(hit, w):
            return block[max(0, len(left)+hit.start()-w):len(left)+hit.end()+w]
        for hit in audit.END.finditer(t):
            c = scope(hit,170)
            if re.search("options market information",c,re.I) and re.search("95%",scope(hit,620)):
                print("NOTE",slot,i+1,hit.group(1),flush=True)
        for hit in audit.TITLE.finditer(t):
            c = scope(hit,110)
            if re.search(r"20[1]\d",audit.date_text(c)):
                tag = re.sub(r"[^a-z]+"," ",c.lower()).strip()
                print("TITLE",slot,i+1,tag,flush=True)
        for hit in WITNESS.finditer(t):
            c = scope(hit,185)
            relevant = re.search(r"correct|amend|errat|originally|publish|releas|supersed|updat|post(?:ed|ing)",hit.group(),re.I)
            if not (relevant or audit.DT.search(c) or re.search(r"(?:revis|chang|issu).*?(?:edition|this issue|this publication|this report|this release)", c, re.I)):
                continue
            tag = re.sub(r"[^a-z]+"," ",scope(hit,60).lower()).strip()
            if tag not in seen:
                print(slot,i+1,tag,flush=True)
            seen.add(tag)


def verify():
    sources=list(csv.DictReader(open("documents.csv")))
    assert len(sources) == 72 and all(r["state"]!="denied" for r in sources)
    seen=set()
    with requests.Session() as session, open("context_check.csv","x") as fp:
        c=csv.writer(fp,lineterminator="\n")
        c.writerow(["slot","http","sha_match"])
        for src in sources:
            if src["state"] not in ("document","uncertain_title"):
                continue
            assert src["source"] in audit.names(src["slot"])
            audit.time.sleep(.7)
            r=session.get(src["source"],allow_redirects=False,timeout=25)
            ok = r.status_code==200 and audit.hashlib.sha256(r.content).hexdigest()==src["sha256"]
            c.writerow([src["slot"], r.status_code, int(ok)])
            fp.flush()
            if r.status_code in (401,403,429):
                raise RuntimeError("denied")
            if ok and src["state"]=="uncertain_title":
                with pymupdf.open(stream=r.content,filetype="pdf") as doc:
                    t = audit.norm(doc[0].get_text())
                    print("COVER",src["slot"],re.sub(r"\d+", "",t[:135]),flush=True)
                continue
            if ok:
                inspect_pages(r.content,src["slot"],seen)


if __name__=="__main__":
    verify()
