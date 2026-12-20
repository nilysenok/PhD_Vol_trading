"""Read only the 27 approved public summaries at a fixed commit. No source prices or new calls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HEAD="2d4f77518dffc1ef32b1a328104c0a27deb2fda4"
ROOT="docs/otchety/strategy40/S5/report01/published_R_01"
PIN="d90e3e1b40ce9b1d851a8e21cc98a2d9fc4217dec1ece313462981dca6f55248"
READ={"composition","funnel","known_market","moves","opportunity","rights","support","units","ticker_year"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def git(k=""):
    require(k.isidentifier() or k=="","name")
    path=ROOT+("/"+k if k else "")+".jsonl"
    return subprocess.check_output(["git","show",HEAD+":"+path],cwd=HERE)


def get():
    blob=git()
    require(sha(blob)==PIN,"commit")
    start,end=map(json.loads,blob.splitlines())
    require(start["event"]=="START" and start["scope"]["mode"]=="R" and start["scope"]["N"]==20608 and
            start["scope"]["advance"] is False and end["event"]=="SUCCESS" and end["calls"]==0 and
            len(end["files"])==27 and end["used"]==2828186,"source")
    result={}
    for k,item in end["files"].items():
        raw=git(k)
        require(sha(raw)==item["sha"] and len(raw)==item["bytes"],"digest "+k)
        if k not in READ:
            continue
        lines=iter(map(json.loads,raw.splitlines()))
        h=next(lines)
        result[k]=h,list(lines)
    require(set(result)==READ,"coverage")
    return result


def frames(data):
    import pandas as pd
    result={}
    for k,(h,groups) in data.items():
        rows=[r for group in groups for r in group]
        require(len(rows)==h["rows"] and all(len(r)==len(h["columns"]) for r in rows),k)
        result[k]=pd.DataFrame(rows,columns=h["columns"])
    return result


def subset(f,name):
    return f.loc[f.book==name].drop(columns=["book"]).reset_index(drop=True)


def summarize(data):
    tables=frames(data)
    opt=tables["opportunity"]
    parts={}
    for part,days in (("R1",1043),("R2",783)):
        x=opt[opt.part==part]
        for key in ("AI","AD","A","B","BP","C","CQ","CM"):
            require(subset(x,key).n.sum()==days*17,"17 x weekdays")
        b=subset(x,"B")
        require(b.equals(subset(x,"BP")),"previous-day rule")
        count=int(b.own_complete.sum())
        miss=int(b.loc[b.rule=="MISSING_PREVIOUS","n"].sum())
        require(count+miss==days*17 and count<16 and count==int(b.loc[b.rule=="NO_EVENT","n"].sum()),
                "prior completeness")
        c=subset(x,"C")
        for key in ("CM","CQ"):
            peer=subset(x,key)
            require(peer.drop(columns="edge").equals(c.drop(columns="edge")),"shared raw opportunities")
            require(peer.edge.sum()==0,"no earlier requirement in controls")
        y=c[c.rule=="MISSING_MARKET"]
        t4=y[y.t==4]
        require(y.t.between(4,10).all() and (y.edge==y.n*(y.t==4)).all()
                and c.peers_complete.sum()==0 and len(t4)==1,"structural layer")
        require(count==c.own_complete.sum(),"same calendar")
        parts[part]=dict(days=days,keys=days*17,full=count,missing=miss,
                         no_market=int(y.n.sum()),edge=int(t4.n.sum()),edge_dates=int(t4.dates.sum()),
                         after=int(y.loc[y.t>4,"n"].sum()))
    require(sum(v["full"] for v in parts.values())<16,"basket impossibility")
    ty=tables["ticker_year"]
    duplicate=["B","BP","C","CM","CQ"]
    combined=["E_"+k for k in duplicate]
    def annual(k):
        ordered=subset(ty,k).sort_values(["year","t"]).reset_index(drop=True)
        require(not ordered.duplicated(["year","t"]).any() and len(ordered)==119,
                "complete annual panel")
        return ordered
    empty=annual("B")
    require(empty[["buy","sell","active","exp","net","fee"]].eq(0).all().all(),"nonempty")
    ref=annual("E_REF")
    r=tables["rights"]
    def states(k):
        return subset(r,k).sort_values(["part","night","result"]).reset_index(drop=True)
    for k,j in zip(duplicate,combined):
        require(annual(k).equals(empty) and subset(r,k).empty,"empty branches")
        peer=annual(j)
        require(ref[["year","t","buy","sell","active"]].equals(peer[["year","t","buy","sell","active"]]),
                "active carriers")
        require(states("E_REF").equals(states(j)) and states(j).night.all(),"same night counts")
    comp=tables["composition"]
    require((comp.combined==comp.alone).all(),"composition change")
    acts={}
    for key in ["REF118","E_REF","AI","AD","A","E_AI","E_AD","E_A"]:
        p=annual(key)
        acts[key]=dict(entries=int(p.buy.sum()),days=int(p.active.sum()),nonempty=int((p.buy>0).sum()))
    for k in ("AI","AD","A"):
        require(acts["E_"+k]["entries"]==acts[k]["entries"]+acts["E_REF"]["entries"],"combined count")
        acts["E_"+k]["active_gap"]=acts[k]["days"]+acts["E_REF"]["days"]-acts["E_"+k]["days"]
    report=dict(parts=parts,empty=duplicate,night_only=combined,activity=acts)
    print(report)
    return report


def run(num):
    require(num.isascii() and len(num)==2 and num.isdecimal(),"number")
    with (HERE/("review"+num+".jsonl")).open("xb") as file:
        def emit(event,**fields):
            file.write((json.dumps(dict(event=event,calls=0,**fields),sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        emit("START",public=PIN,commit=HEAD,code=sha(Path(__file__).read_bytes()),tables=sorted(READ))
        try:
            emit("SUCCESS",**summarize(get()))
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    run(sys.argv[1])
