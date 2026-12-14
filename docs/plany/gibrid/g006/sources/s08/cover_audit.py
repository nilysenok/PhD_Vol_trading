"""S08-Mb. Independent geometric inspection of the first PDF page. No numeric market fields."""
from pathlib import Path
import calendar
import csv
import hashlib
import re
import time
import unicodedata

import pymupdf
import requests

import audit
from summarize import rows, wti

PAT = re.compile(r"\bshort *term energy (?:and (summer|winter) fuels )?outlook\b")
SEASON = {"2015-04": "summer", "2015-10": "winter"}


def normalize(text):
    return re.sub("[^a-z0-9]+", " ", unicodedata.normalize("NFKC",text).lower()).strip()


def ordered(blocks, height):
    # Sort geometric lines. Small height offsets within a single line can be
    # caused by mixed type sizes. Use the line midpoint on the page.
    lines = []
    for block in blocks:
        if block["type"]!=0:
            continue
        for line in block["lines"]:
            x,top,_,bottom=line["bbox"]
            spans=sorted(line["spans"],key=lambda s:s["bbox"][0])
            tokens=normalize("".join(s["text"] for s in spans))
            if tokens:
                lines.append(((top+bottom)/2,x,tokens))
    return [(v/height,x,t) for v,x,t in sorted(lines)]


def classify(slot, lines):
    year, m=map(int,slot.split("-"))
    month_pattern=rf"\b{calendar.month_name[m].lower()} {year}\b"
    top=" ".join(s for y,_,s in lines if y<0.5)
    full=" ".join(s for _,_,s in lines)
    has_month=int(bool(re.search(month_pattern,top)))
    hits=list(PAT.finditer(top))
    labels=[]
    for match in hits:
        kind=match.group(1) or "standard"
        tail=top[match.end():].strip()
        if kind!="standard" and not re.match(r"^steo\b",tail):
            kind="unknown"
        if re.match(r"^and (summer|winter) fuels",tail):
            kind="unknown"
        labels.append(kind)
    label=labels[0] if labels and has_month else "unknown"
    first=hits[0].start() if hits else None
    later=[m for m in PAT.finditer(full) if not m.group(1) and first is not None and m.start()>first]
    def ypart(pos):
        n=0
        for y,_,txt in lines:
            if pos<n+len(txt):
                return round(y,5)
            n+=len(txt)+1
        raise AssertionError
    return dict(title=label,month=has_month,first_y=ypart(first) if first is not None else "",
                top_hits="|".join(labels),later_standard=len(later),
                later_y="|".join(str(ypart(m.start())) for m in later),
                lower_standard=sum(ypart(m.start())>=.5 for m in later))


def check_doc(src, data, win):
    k=src["slot"]
    sha=hashlib.sha256(data).hexdigest()
    info=dict(slot=k,sha256=sha,prior=SEASON.get(k,"standard"),title="unknown")
    if sha!=src["sha256"]:
        return dict(info,state="different_bytes")
    with pymupdf.open(stream=data,filetype="pdf") as doc:
        page=doc[0]
        blocks=page.get_text("dict",flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
        info.update(classify(k,ordered(blocks,page.rect.height)))
        if info["title"]=="unknown":
            return dict(info,state="uncertain")
        if info["title"]==info["prior"]:
            return dict(info,state="unchanged")
        ev=list(audit.scan(k,[audit.norm(p.get_text()) for p in doc]))
        d,pg,method=wti(k,ev)
        return dict(info,state="changed",end=d,pages=pg,method=method,match=int(bool(d) and win["window_end"]==d))


def main():
    card=Path("ADD_COVER.md").read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(card)).encode()+b"\x00"+card).hexdigest()
    assert blob=="f0e9ab63e288390d7afec1821c171a9ba955d115"
    srcs=rows("documents.csv")
    win={r["slot"]:r for r in rows("windows.csv")+rows("seasonal_windows.csv")}
    assert len(srcs)==len(win)==72
    dest=Path("cover_results.csv")
    done=rows(dest) if dest.exists() else []
    assert not any(r["state"]=="denied" for r in done)
    assert [r["slot"] for r in done]==[r["slot"] for r in srcs[:len(done)]]
    of,ow=audit.output("cover_results.csv",("slot state prior title month first_y top_hits "
        "later_standard later_y lower_standard end pages method match sha256").split())
    lf,lw=audit.output("cover_requests.csv",audit.LOG)
    stop=False
    with of,lf,requests.Session() as session:
        for src in srcs[len(done):]:
            k,url=src["slot"],src["source"]
            assert url==next(audit.names(k))
            info=dict(slot=k,state="unverified" if stop else "technical",title="unknown")
            if not stop:
                for attempt in (1,2):
                    time.sleep(.7 if attempt==1 else 4)
                    try:
                        r=session.get(url,timeout=25,allow_redirects=False)
                        code=r.status_code
                    except requests.exceptions.SSLError:
                        code="TLS"
                    except requests.RequestException:
                        code="network"
                    lw.writerow(dict(slot=k,url=url,attempt=attempt,http=code))
                    lf.flush()
                    if code in {401,403,429,"TLS"}:
                        info.update(state="denied")
                        stop=True
                        break
                    if code==200 and r.content.startswith(b"%PDF"):
                        info=check_doc(src,r.content,win[k])
                        break
                    if code!="network" and code<500:
                        break
            ow.writerow(info)
            of.flush()
            if info["state"]!="unchanged":
                print(k,info["state"],info["title"],flush=True)


if __name__=="__main__":
    main()
