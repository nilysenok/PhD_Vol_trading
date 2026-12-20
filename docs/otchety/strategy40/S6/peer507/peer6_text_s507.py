"""One new reading of result03 only. Verification later reads only the text receipt and the review."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime,timezone
from codec_s507 import sha,packed,parse
from model_s507 import check
from peer6_panels_s507 import make

HERE=Path(__file__).resolve().parent
ORIGINAL="df52dffe8a277fc3a2f1e0526cb361a640af60fc2b7cee33de1cabfe32a38b28"
COMMIT="ac9745ffd"
METHOD="cd051bbd00959c298e874c1f122e640844c2b9eb8d064acd178ba15a47fb2554"
PATH=HERE/"print01.jsonl"
MODULES=("peer6_panels_s507.py","peer6_text_s507.py","test_peer6_text_s507.py",
         "model_s507.py","codec_s507.py","exact_s507.py")
LIMIT=128*1024


def pins():
    return {f:sha((HERE/f).read_bytes()) for f in MODULES}


def analyze(raw):
    check(sha(raw)==ORIGINAL,"sole receipt")
    a,b,c,d=map(parse,raw.splitlines())
    check([x["event"] for x in (a,b,c,d)]==["START","SEALED","DECODED","SUCCESS"]
          and all(x["calls"]==0 for x in (a,b,c,d)),"sequence")
    check(a["trial"]=="03" and a["N"]==21082 and len(a["code"])==38 and
          sha(packed(a["code"]))==METHOD,"method")
    check(len(b["files"])==len(c["rows"])==44 and sum(c["rows"].values())==46276
          and c["rows"]=={k:q["rows"] for k,q in b["files"].items()},"sizes")
    result=d["result"]
    panels,facts=make(result)
    facts.update(proofs=c["proofs"],n_rows=sum(c["rows"].values()),exchanges=result["exchanges"],
                 differences=result["differences"],n_panels=len(panels),
                 n_lines=sum(len(z.splitlines())-2 for z in panels.values()))
    return dict(panels=panels,facts=facts)


def generate():
    check(shutil.disk_usage(HERE).free>10*2**30+LIMIT,"reserve")
    code=pins()
    with PATH.open("xb") as f:
        def emit(event,**items):
            raw=packed(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,calls=0,**items))
            check(len(raw)+f.tell()<=LIMIT and f.write(raw)==len(raw),"receipt")
            f.flush()
            os.fsync(f.fileno())
        start=time.monotonic()
        emit("START",code=code,source=ORIGINAL,commit=COMMIT,mode="own")
        try:
            blob=subprocess.check_output(["git","show",COMMIT+":./result03.jsonl"],cwd=HERE)
            source=(HERE/"result03.jsonl").read_bytes()
            check(source==blob,"Git and copy")
            values=analyze(source)
            check(code==pins() and len(packed(values))+f.tell()+2048<=LIMIT,"pins and quota")
            emit("SUCCESS",**values,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:160],elapsed=time.monotonic()-start)
            raise


def verify(raw,expected,document,code):
    check(len(expected)==64 and sha(raw)==expected,"text receipt")
    a,b=map(parse,raw.splitlines())
    check(a["event"]=="START" and b["event"]=="SUCCESS" and a["calls"]==b["calls"]==0
          and a["code"]==code and a["source"]==ORIGINAL and a["commit"]==COMMIT,"origin")
    lines=[x for x in document.splitlines() if x.startswith("|")]
    expected_rows=[x for v in b["panels"].values() for x in v.splitlines()]
    check(len(lines)==len(expected_rows) and all(document.count(v)==1 for v in b["panels"].values()),
          "printed comparison")
    check(expected in document and ORIGINAL in document,"published sources")
    print("PASS",b["facts"]["n_panels"],b["facts"]["n_lines"])


if __name__=="__main__":
    if sys.argv[1:]==["generate"]:
        generate()
    elif len(sys.argv)==3 and sys.argv[1]=="verify":
        verify(PATH.read_bytes(),sys.argv[2],(HERE/"RESULT.md").read_text(),pins())
    else:
        raise ValueError("unknown argument")
