"""One strict second review. Empty four-way matches cannot carry descriptors."""
from fractions import Fraction as Q
import json
import pandas as pd
from shape505 import REV,SHA,signature
from published505 import (read,HERE,decode,digest,emit,receipt,blob,KEYS,require,COUNT,N,unpack,
                          audit,book_tests,selection_counts,portfolios,PARTS,PREFIXES)
from precision505 import direction
from cash505 import Check

DIAG="c866f2cc6bedfeceadb3693a012b5b08da03caf47630f266a71ad5e6d342c59a"
CODE="40438896848e34a67a18e1c3a5d492f11d25ca42a7f5941de26ca9e2b87f5cf6"
AUX="initial old new first_range repeat_range lag bars".split()
EXTRA=[k+str(side) for side in (2,3) for k in AUX]
EMPTY="means contrasts prefix within contrast sign fresh exact agreement".split()


def scope():
    raw=read(HERE/"shape01.jsonl")
    require(digest(raw)==DIAG,"diagnosis")
    start,end=map(decode,raw.splitlines())
    pins,known=signature()
    require(pins["method"]["reader"]==CODE and start==dict(pins,event="START",calls=0),"earlier code")
    old=known["support"]["columns"]
    require(end==dict(event="COMPARED",calls=0,files=35,rows=43366,different={"support":dict(
        absent=sorted(EXTRA),added=[],same_order=True,actual=old[:-14])}),"headers")
    act=dict(attempt="02",commit=REV,sha=SHA,count=COUNT,diagnosis=DIAG)
    require(decode(read(HERE/"public505_02.json"))==act,"act")
    return dict(prior=pins,scope=act,code={p:digest(read(HERE/p)) for p in
           ("published505_02.py","test_shape505.py","CORRECTION.md")}),known


def check_schema(t,known):
    require(set(t)==set(known),"keys")
    for k,data in t.items():
        cols=known[k]["columns"]
        if k=="support":
            require(cols[-14:]==EXTRA,"expected order")
            cols=cols[:-14]
        require(list(data.columns)==cols,"schema "+k)
    rows=t["support"]
    four=rows[rows.sides.eq(4)]
    expected={(p+l,r) for l in ("C_XX","C_YY") for p in PREFIXES for r in PARTS}
    require(len(four)==8 and set(zip(four.book,four.part))==expected,"four-way keys")
    matched=["matched"+str(i)+"_"+k for i in range(4) for k in ("dates","tickers","n")]
    require(four[["weight","common",*matched]].eq(0).all().all(),"nonempty match")
    require(four[EMPTY].isna().all().all() and four.status.eq("INSUFFICIENT").all(),"four-way estimates")
    require(four[[x+str(i) for i in (0,1) for x in AUX]].isna().all().all(),"unexpected descriptors")


def concentration(t):
    near=Check()
    out={}
    cols={"xs":"x","net":"net","fee":"fee","rf":"funding","buy":"n"}
    tickers=t["ticker_year"].copy()
    tickers["year"]=tickers.year.astype(int)
    by=tickers.set_index(["book","year","t"]).to_dict("index")
    clock=t["clock"].set_index(["book","part"]).to_dict("index")
    for pre in PREFIXES:
        a,b=pre+"C",pre+"N"
        rows=out[a]={}
        for part in (*PARTS,"R"):
            selected=[(y,tic) for book,y,tic in by if book==a and
                      (part=="R" or (y<=2018)==(part=="R1"))]
            local=[u for u in selected if u[1]=="MTLR" and u[0] in (2015,2016)]
            require(len(local)==(0 if part=="R2" else 2),"MTLR keys")
            def calc(q):
                dif={k:sum((Q(by[a,y,s][k])-Q(by[b,y,s][k]) for y,s in q),Q(0)) for k in cols}
                near(float(dif["net"]-dif["rf"]),float(dif["xs"]),"ticker X")
                dif["gross"]=dif["net"]+dif["fee"]
                return dif
            all_keys=calc(selected)
            chosen=calc(local)
            other=calc([u for u in selected if u not in local])
            parts=PARTS if part=="R" else [part]
            stamps={k:sum((Q(clock[a,r][name])-Q(clock[b,r][name]) for r in parts),Q(0))
                    for k,name in cols.items()}
            for k,v in stamps.items():
                near(float(v),float(all_keys[k]),"clock "+k)
                require(all_keys[k]==chosen[k]+other[k],"loss of precision")
            def fmt(d):
                return {k:float(v) for k,v in d.items()}
            rows[part]=dict(stock=fmt(all_keys),clock=fmt(stamps),MTLR=fmt(chosen),rest=fmt(other),
                    signs=[direction(v["xs"]) for v in (all_keys,stamps)],
                    fee_share=float(chosen["fee"]/all_keys["fee"]) if local and all_keys["fee"] else None,
                    annual={str(y):fmt(calc([(y,tic)])) for y,tic in local})
    return dict(rows=out,equalities=near.count,peak=near.peak)


def run():
    pins,known=scope()
    target=HERE/"result02.jsonl"
    with target.open("xb") as file:
        emit(file,"START",**pins)
        try:
            buf=blob(REV)
            receipt(buf,SHA)
            t=unpack(buf,SHA,lambda key:blob(REV,key),"R",N)
            check_schema(t,known)
            require(sum(map(len,t.values()))==43366,"inventory")
            emit(file,"VERIFIED",tables=len(KEYS),rows=43366,empty_four=8)
            result=audit(t,N)
            result["books"]=book_tests(t)
            result["selection"]=selection_counts(t)
            result["portfolios"]=portfolios(t)
            result["concentration"]=concentration(t)
            require((pins,known)==scope(),"code drift")
            json.dumps(result,allow_nan=False)
        except BaseException as e:
            emit(file,"ERROR",message=repr(e)[:600])
            raise
        emit(file,"SUCCESS",**result)
    print("SUCCESS",digest(read(target)),result["numeric"],result["peak"])


if __name__=="__main__":
    run()
