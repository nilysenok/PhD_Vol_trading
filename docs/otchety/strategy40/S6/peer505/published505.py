"""A single authorized peer review of exactly 35 public summary tables, pinned in Git."""
import json,re,subprocess
from math import fsum
from schema505 import HERE,digest,emit,require,SCHEMA,MATRIX
from reader505 import KEYS,unpack,decode,read
from review505 import audit,code
from precision505 import PARTS,PREFIXES

ROOT="docs/otchety/strategy40/S5/report05/published505_R_01"
METHOD="34556519dcbdd4c340ce73739bfb0b434e132c7e0f3ce1e44699ad2a435a205f"
TRIAL="ca63ec39451abac5d001b2eab53935fb6cea5cab73a9a2eb3a96c15dde266815"
COUNT="1b42f6564a7a8316050a18a98907908273b0ab74ba6748f362ee79fdb2472316"
N=20888
FAMILIES={"A":("N","MA","OA","M"),"B":("N","MB","OB","M"),"C":("N","M","L","CP","CH")}
REQUIRED={"A":("A","A_O"),"B":("B","B_O"),"C":("C_M","C_L","C_RX","C_RY","C_DX","C_DY")}


def setup():
    require(digest(read(HERE/"PROTOCOL.md"))==METHOD,"method")
    expected=read(HERE/"matrix01.jsonl")
    require(digest(expected)==TRIAL,"test")
    header,loaded,start,last=map(decode,expected.splitlines())
    pins=code()
    require(header["sha"]==MATRIX and header["format"]==SCHEMA and start["pins"]==pins and
            header["keys"]==sorted(KEYS) and last["event"]=="SUCCESS" and
            (last["support"]["full"]["disagreements"],last["support"]["excluded"]["disagreements"])==(0,0) and
            len(last["graphs"]["changed"])==4 and last["tails"]==216 and
            all("diagnostic" not in last[k] for k in ("timing","signs","graphs","economic","capacity","effects")),"trial")
    return dict(pins=pins,reader=digest(read(HERE/"published505.py"))),loaded["layout"]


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
    require(scope["mode"]=="R" and scope["round"]=="S505" and scope["trial"]=="01" and
            scope["N"]==N and scope["count"]==COUNT and scope["calls"]==0 and scope["decision"]=="GO","scope")
    require(end["coordinates"]==end["edge_changes"]==0,"coordinates")
    require(end["graph"]=="AGREE" and set(end["files"])==KEYS and 0<end["used"]<16*1024**2,
            "aggregate keys or budget")


def book_tests(t):
    cash=t["clock"].set_index(["book","part"]).to_dict("index")
    comparisons=t["differences"].set_index(["a","b","part"]).to_dict("index")
    stages=t["stage"].set_index(["book","part"]).to_dict("index")
    powers=t["support"].set_index(["book","part"]).to_dict("index")
    states=t["states"].set_index(["book","part","state"]).to_dict("index")
    rows={}
    for prefix in PREFIXES:
        for part in PARTS:
            for center,controls in FAMILIES.items():
                day=cash[center,part]
                a=prefix+center
                compared=[prefix+c for c in controls]+(["E_REF"] if prefix else [])
                stage=stages[a,part]
                votes={}
                for b in compared:
                    v=comparisons[a,b,part]
                    votes[b]={k:v[k] for k in ("net","gross","fee","rf","xs","k","clean")}
                    votes[b]["ok"]=v["net"]>0 and v["xs"]>0 and v["clean"]>0 and v["k"]>=0
                failed={k for k,v in votes.items() if not v["ok"]}
                required=REQUIRED[center]
                group=[powers[prefix+name,part] for name in required]
                enough=[g for g in group if g["status"]=="SUPPORTED"]
                reject=any(g["sign"]<=0 for g in enough)
                unstable=any(not g["agreement"] for g in enough)
                state=("REJECT" if reject else "INSUFFICIENT" if len(enough)!=len(group) else
                       "UNSTABLE" if unstable else "POSITIVE")
                day_pos=day["net"]>0 and day["x"]>0
                require(stage["required"]==state and stage["day"]==day_pos,"stage evidence")
                require(stage["money"]==(not failed),"money gate")
                require(set(filter(None,stage["failed"].split(",")))==failed,"failed controls")
                retry=[states[a,part,s] for s in dict(A="X",B="Y",C="XY")[center]]
                retry_state=("REJECT" if any(h["supported"] and h["net"]<=0 for h in retry) else
                             "INSUFFICIENT" if any(not h["supported"] for h in retry) else "POSITIVE")
                require(stage["retry"]==retry_state and stage["eligible"]==len(group)
                        and stage["sufficient"]==len(enough),"retry")
                rows[a+"_"+part]=dict(support=state,failed=sorted(failed),day=day_pos,votes=votes,
                                      retry=retry_state,states=[dict(n=h["n"],net=h["net"],dates=h["dates"],
                                        stocks=h["stocks"],unit=h["unit"] if h["n"] else None,
                                        hurdle=h["hurdle"] if h["n"] else None) for h in retry],
                                      net=cash[a,part]["net"],xs=cash[a,part]["x"])
    return rows


def selection_counts(t):
    metrics={}
    for part in PARTS:
        z=t["shapes"].loc[lambda r:r.part.eq(part)]
        for state in ("X","Y"):
            d=z[z.state.eq(state)]
            group=t["funnel"].loc[lambda r:r.part.eq(part)&r.state.eq(state)]
            metrics[state+"_"+part]=dict(
                total=int(d.n.sum()),complete=int(d.loc[d.complete.eq(True),"n"].sum()),
                old=int(d.loc[d.old.eq(True),"n"].sum()),local=int(d.loc[d.local.eq(True),"n"].sum()),
                record=int(d.loc[d.record.eq(True),"n"].sum()),
                first_d={str(k):int(n) for k,n in d.groupby("first_d").n.sum().items()},
                phases={str(k):int(n) for k,n in d.groupby("phase").n.sum().items()},
                by_book={r.book:dict(n=r.n,accepted=r.accepted,filled=r.filled,rejected=r.rejected,
                                      incomplete=r.incomplete,occupied=r.occupied,ban=r.ban) for r in group.itertuples()})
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
    act=decode(read(HERE/"public505.json"))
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
            require(act==decode(read(HERE/"public505.json")),"act drift")
            json.dumps(result,allow_nan=False)
        except BaseException as e:
            emit(file,"ERROR",message=repr(e)[:600])
            raise
        emit(file,"SUCCESS",**result)
    print("SUCCESS",digest(read(target)),result["numeric"],result["peak"])


if __name__=="__main__":
    run()
