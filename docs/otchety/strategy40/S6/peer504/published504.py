"""A single authorized peer review of exactly 35 public summary tables, pinned in Git."""
import json,re,subprocess
from math import fsum
from schema504 import HERE,digest,emit,require,SCHEMA,MATRIX
from reader504 import KEYS,unpack,decode,read
from review504 import audit,code
from precision504 import PARTS,PREFIXES

ROOT="docs/otchety/strategy40/S5/report04/published504_R_01"
METHOD="8842d5674f2256abc590448b909d878023396aa12975b9e00a5812d89f99a3f0"
TRIAL="bdab4d11702f98c02747d13ce69b9c746032a47af3599c16edc99f8eb0586e75"
COUNT="47f50990fd16c26dc6316a0f3dd4d3126274e4d9d2b18f95e2f930972dfbaa7e"
N=20796
FAMILIES={"A":("AT",),"B":("BI","BN","BA"),"C":("CX","CL","CH")}


def setup():
    require(digest(read(HERE/"PROTOCOL.md"))==METHOD,"method")
    expected=read(HERE/"matrix01.jsonl")
    require(digest(expected)==TRIAL,"test")
    header,loaded,start,last=map(decode,expected.splitlines())
    pins=code()
    require(header["sha"]==MATRIX and header["format"]==SCHEMA and start["pins"]==pins and
            header["keys"]==sorted(KEYS) and last["event"]=="SUCCESS" and
            (last["full"]["disagreements"],last["excluded"]["disagreements"])==(38,740) and
            all("diagnostic" not in last[k] for k in ("timing","signs","graphs","economic")),"trial")
    return dict(pins=pins,reader=digest(read(HERE/"published504.py"))),loaded["layout"]


def blob(commit,key=None):
    require(re.fullmatch("[a-f0-9]{40}",commit) and (key is None or key in KEYS),"path")
    name=ROOT+("/"+key if key else "")+".jsonl"
    raw=subprocess.check_output(["git","cat-file","blob",commit+":"+name],cwd=HERE)
    require(0<len(raw)<16*1024**2,"size")
    return raw


def receipt(buf,sha):
    require(digest(buf)==sha,"publication")
    start,end=map(decode,buf.splitlines())
    scope=start["scope"]
    require(type(scope["N"])==type(scope["calls"])==type(end["used"])==int,"counter types")
    require(scope["mode"]=="R" and scope["round"]=="S504" and scope["trial"]=="01" and
            scope["N"]==N and scope["count"]==COUNT and scope["calls"]==0 and scope["decision"]=="GO","scope")
    require(end["graph"]=="AGREE" and set(end["files"])==KEYS and 0<end["used"]<16*1024**2,
            "aggregate keys or budget")


def book_tests(t):
    cash=t["clock"].set_index(["book","part"]).to_dict("index")
    comparisons=t["differences"].set_index(["a","b","part"]).to_dict("index")
    stages=t["stage"].set_index(["book","part"]).to_dict("index")
    powers=t["support"].set_index(["book","part"]).to_dict("index")
    rows={}
    for prefix in PREFIXES:
        for part in PARTS:
            for center,controls in FAMILIES.items():
                day=cash[center,part]
                a=prefix+center
                compared=[prefix+c for c in (*controls,"T","Q")]+(["E_REF"] if prefix else [])
                stage=stages[a,part]
                votes={}
                for b in compared:
                    v=comparisons[a,b,part]
                    votes[b]={k:v[k] for k in ("net","gross","fee","rf","xs","k","clean")}
                    votes[b]["ok"]=v["net"]>0 and v["xs"]>0 and v["clean"]>0 and v["k"]>=0
                failed={k for k,v in votes.items() if not v["ok"]}
                required={"A":("A",),"B":("B","B_N","B_acc"),"C":("C","C_L","C_H")}[center]
                group=[powers[prefix+name,part] for name in required]
                enough=[g for g in group if g["status"]=="SUPPORTED"]
                reject=any(g["sign"]<=0 for g in enough)
                unstable=any(not g["agreement"] for g in enough)
                state=("REJECT" if reject else "INSUFFICIENT" if len(enough)!=len(group) else
                       "UNSTABLE" if unstable else "POSITIVE")
                day_pos=day["net"]>0 and day["x"]>0
                require(stage["required"]==state and stage["day"]==day_pos,"stage evidence")
                require(stage["money"]==(not failed),"money gate")
                rows[a+"_"+part]=dict(support=state,failed=sorted(failed),day=day_pos,votes=votes,
                                      net=cash[a,part]["net"],xs=cash[a,part]["x"])
    return rows


def selection_counts(t):
    metrics={}
    for part in PARTS:
        for slot in (16,32):
            rows=t["shapes"]
            rows=rows[(rows.branch=="A") & (rows.part==part) & (rows.t==slot)]
            metrics[part+"_"+str(slot)]=dict(
                total=int(rows.n.sum()),members=int(rows.members.sum()),pairs=int(rows.pairs.sum()),
                grid=int(rows.loc[rows.grid.astype(bool),"n"].sum()),
                classes={str(key):int(n) for key,n in rows.groupby("state").n.sum().items()})
    return metrics


def portfolios(t):
    totals={}
    for key,v in t["scores"].set_index("book").to_dict("index").items():
        if key not in {"A","B","C","E_REF","E_A","E_B","E_C"}:
            continue
        row={k:v[k] for k in ("sh","annual","dd","days","measure","w5","exposure","trades",
                              "gate_dd","gate_measure","gate_sh","gate_positive","gate_w5")}
        parts=t["clock"].loc[lambda r:r.book.eq(key)]
        for col in ("net","fee","funding","k","x","forced","open_day","clean","rollover","censored"):
            row[col]=fsum(parts[col])
        totals[key]=row
    return totals


def run():
    act=decode(read(HERE/"public504.json"))
    require(set(act)=={"commit","sha","count","attempt"} and re.fullmatch("[0-9]{2}",act["attempt"])
            and re.fullmatch("[a-f0-9]{40}",act["commit"]) and act["count"]==COUNT and
            re.fullmatch("[a-f0-9]{64}",act["sha"]),"scope act")
    commit=act["commit"]
    pins,known=setup()
    target=HERE/("result"+act["attempt"]+".jsonl")
    with target.open("xb") as file:
        emit(file,"START",source=act,code=pins,method=METHOD,proof=TRIAL,tables=sorted(KEYS))
        try:
            buf=blob(commit)
            receipt(buf,act["sha"])
            tables=unpack(buf,act["sha"],lambda k:blob(commit,k),"R",N)
            require(all(list(t.columns)==known[k]["columns"] for k,t in tables.items()),"schema")
            emit(file,"VERIFIED",rows=sum(map(len,tables.values())),tables=len(tables))
            result=audit(tables,N)
            result["books"]=book_tests(tables)
            result["selection"]=selection_counts(tables)
            result["portfolios"]=portfolios(tables)
            require((pins,known)==setup(),"code drift")
            require(act==decode(read(HERE/"public504.json")),"act drift")
            json.dumps(result,allow_nan=False)
        except BaseException as e:
            emit(file,"ERROR",message=repr(e)[:600])
            raise
        emit(file,"SUCCESS",**result)
    print("SUCCESS",digest(read(target)),result["numeric"],result["peak"])


if __name__=="__main__":
    run()
