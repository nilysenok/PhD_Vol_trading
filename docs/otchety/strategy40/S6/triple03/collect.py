"""One recorded extraction from signed R reports. No raw books, trade keys or sessions."""
import csv,hashlib,json,os,subprocess,sys
from pathlib import Path
from math import fsum

HERE=Path(__file__).resolve().parent
SIX=HERE.parent
sys.path.insert(0,str(SIX/"study04"))
from aggregate_s604 import NAMES,one,require
from check_totals import audit
from report_actions import evening

BASE="docs/otchety/strategy40/"
S6="a4c2e088abba198b96f990cc90a6ec4377b4eabe"
TEXT={
"S6/study04/REPORT.md":("aa124037a","687d89d4a5675b37e26a66c0513eed1b70aba8b8"),
"S5/report04/REPORT.md":("28a0bf576","6e1509b49f7221cb56dabdd3459f5b3aed63fde4"),
"S5/report04/PATH.md":("28a0bf576","a1aed85eb80d6f193d87efa671f0d1612a7b5c7f"),
"S5/report04/VERIFY.md":("28a0bf576","9ff51132aa5663daf5a5014d7405fe8fde5991be"),
"S5/report04/REVISION.md":("28a0bf576","d3ade62aeb25ccc649fbee6d7600cd0482ec134c"),
"S5/report05/REPORT.md":("b56150c24","0693a0a33b8cad4c3ec686aa733d32b690e832b0"),
"S5/report05/PATH.md":("b56150c24","8f3951cf6a924a0d0d8548c3a4fe5cf71fd6fe13"),
"S5/report05/VERIFY.md":("adb5bdbc9","949f6c308be97e20e4d5aaa546cee005bee7ac30"),
"S5/report05/REVISION.md":("adb5bdbc9","4909d14fc9688f634afa2cfeb24f4935840a02e6")}
PINS={
"S505_PAIR_REVIEW.md":("880c7e473","16c437a9eefaae020e6b8cb750cb7ed6629ad4e78c170d8bc75550f1e6a18981"),
"S6/study04/summary01.jsonl":(S6,"dd2ff607975e9c1eaad08bf872c14c6d9282228b2a36f5afc15bf8c9e4ba86b7"),
"S6/peer504/result01.jsonl":("cb06a35fe","91033e7257b527600d9053f56988043613949d7b25069f5d2fce547e9dc8b667"),
"S6/peer505/result02.jsonl":("8a3146d1a","864e4a6398e9addea46f96049de9dacefda44f70f8838af8b1336df66a245025")}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def source(path,revision,pin):
    key=revision+":"+BASE+path
    require(len(pin)==64 or subprocess.check_output(["git","rev-parse",key],cwd=HERE).decode().strip()==pin,"git id")
    raw=subprocess.check_output(["git","cat-file","blob",key],cwd=HERE)
    require(len(pin)==40 or digest(raw)==pin,"source")
    return raw


def deletions(t):
    grid={(r["p"],int(r["year"]),r["t"]):float(r["net"]) for r in t["ticker_year"]}
    names={k[2] for k in grid}
    require(len(names)==17 and len(grid)==len(t["ticker_year"])==19*7*17,"grid")
    out={}
    for path in ("E_A","E_B","E_C"):
        series={(y,s):(grid[path,y,s]-grid["REF",y,s])/17 for y in range(2015,2022) for s in names}
        annual=[fsum(v for (y,s),v in series.items() if y==year) for year in range(2015,2022)]
        for half in ("R1","R2","R"):
            a={k:v for k,v in series.items() if half=="R" or (k[0]<2019)==(half=="R1")}
            orig=fsum(a.values())
            omit_one=orig-min(a.values())
            omit_two=max(fsum(v for (y,t),v in a.items() if y!=year and s!=t) for year,s in a)
            out[path+"_"+half]=dict(total=orig,annual=annual,one=omit_one,two=omit_two)
    return out


def local(t):
    audit(t)
    info={}
    for i,name in enumerate(NAMES):
        r=one(t["scores"],p=name,view="primary")
        d=one(t["days"],field="all",p=name)
        c=one(t["C"],i=i,period="R")
        v=dict(trades=int(float(d["buy"])),sh=float(r["sharpe_ew"]),annual=float(r["dohodnost_pct"]),
               dd=float(r["prosadka_pct"]),days=float(r["dolya_pribylnyh_dnej_pct"]),
               exposure=float(r["ekspoziciya_pct"]),k=float(one(t["S"],i=i,p=5)["k"])/17)
        v.update({k:float(c[j])/17 for j,k in zip(("net","fee","xs","rf"),("net","fee","x","funding"))})
        v["sells"]=int(float(d["sell"]))
        require(abs(v["fee"]-.0005*(v["trades"]+v["sells"])/17)<1e-12,"fee")
        if name.startswith("E_"):
            counts,amounts=evening(t,name)
            v.update(common=list(map(int,counts)),effects=[float(x)/17 for x in amounts])
        info[name]=v
    return dict(portfolios=info,contrasts=t["pairs"],deletions=deletions(t),
                early=[x for x in t["direct"] if x["test"]=="early" and x["exclusion"]=="all"],
                support=[x for x in t["matched"] if x["exclusion"]=="all"])


def extract():
    sources={k:source(k,*v) for k,v in {**TEXT,**PINS}.items()}
    report=tuple(map(json.loads,sources["S6/study04/summary01.jsonl"].splitlines()))[-1]
    require(report["event"]=="SUCCESS" and len(report["files"])==29,"sealed summary")
    t={}
    for key,item in report["files"].items():
        require(key.replace("_","").isalnum(),"table")
        raw=source("S6/study04/tables/"+key+".csv",S6,item["sha"])
        t[key]=list(csv.DictReader(raw.decode().splitlines()))
        require(len(t[key])==item["rows"],"table size")
    docs={k:digest(x) for k,x in sources.items()}
    for k,raw in sources.items():
        if k.endswith(".md"):
            lines=raw.decode().splitlines()
            print(k,digest(raw))
            for line in lines:
                if any(x in line.lower() for x in ("номинал","пополн","доступн","вытесн","остатк","исполнен")):
                    print(line[:450])
    out={}
    for label,path in (("504","S6/peer504/result01.jsonl"),("505","S6/peer505/result02.jsonl")):
        x=json.loads(sources[path].splitlines()[-1])
        require(x["event"]=="SUCCESS" and not x["calls"],"review")
        out[label]={k:x[k] for k in ("books","portfolios","economic","capacity","graphs") if k in x}
    return dict(signatures=docs,files=report["files"],values=dict(out,**{"604":local(t)}))


def run():
    code={p.name:digest(p.read_bytes()) for p in (Path(__file__),*[SIX/"study04"/n for n in
          ("aggregate_s604.py","check_totals.py","report_actions.py")])}
    with (HERE/"audit01.jsonl").open("xb") as f:
        def emit(event,**kw):
            f.write((json.dumps(dict(calls=0,event=event,**kw),allow_nan=False,sort_keys=True)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())
        emit("START",code=code,text=TEXT,files=PINS,counters=[9691,11197,20888])
        try:
            emit("SUCCESS",**extract())
        except BaseException as e:
            emit("STOP",message=repr(e)[:250])
            raise


if __name__=="__main__":
    run()
