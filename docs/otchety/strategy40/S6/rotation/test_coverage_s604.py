"""Coverage after filtering, occupation, market-day deduplication and intersection."""
from math import nextafter
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from events_s604 import NAMES,generate,route
from screen01 import SYMBOLS
from coverage_s604 import support,EXITS,PAIRS,validate
from effects_s604 import assess,total,extract,direct,COLUMNS
from source_s604 import execute
from matched_s604 import author,independent,match
from fixture_s604 import pattern
from test_clock_s604 import ROLES,FRI,day


def frame():
    grid=[]
    for y in (2016,2020):
        for d in pd.bdate_range(f"{y}-03-01",periods=60):
            for i,ticker in enumerate(SYMBOLS):
                k=(d.day+i)%17
                grid.append((ticker,d,k))
    f=pd.DataFrame(grid,columns=["ticker","den","k"])
    for p in NAMES:
        f[p]=f.k<15 if p!="REF" else f.k==15
    for p,q in EXITS:
        f[p]=f[q]=f.k<4
    f["ZB"]=f.k.between(4,8)
    f["both_internal"]=True
    for p in NAMES[1:]:
        f["select_"+p]=f["fill_"+p]=f[p]
        if p.startswith("E_"):
            f["ask_night_"+p]=f["night_"+p]=False
    return f


@pytest.mark.parametrize("role",ROLES)
def test_groups(role):
    f=frame()
    validate(f)
    assert len(set(PAIRS))==25
    g=pd.DataFrame(support(f,role))
    assert len(g)==140 and g.status.eq("PASS").all()
    f["both_internal"]=False
    g=pd.DataFrame(support(f,role))
    assert g[g.status!="PASS"].control.tolist()==["ZB"]*8
    f.loc[0,"E_A"]=False
    with pytest.raises(ValueError):
        validate(f)


@pytest.mark.parametrize("d,t,ok",[(20,5,True),(19,5,False),(20,4,False),(1,17,False)])
def test_threshold(d,t,ok):
    rows=[(s,day,True,.25) for s in SYMBOLS[:t] for day in pd.bdate_range(FRI,periods=d)]
    for role in ROLES:
        assert assess(rows,role)["enough"]==ok
        assert assess(rows[:-1],role)["net"]==(len(rows)-1)/4
        assert assess([],role)["sign"] is None
        assert total([.1,-.1],role)==(0.,0)
        assert total([.1,-nextafter(.1,0)],role)[1]==1


def test_selective_intersection():
    for q in (1,2,3):
        data=[("MTLR",FRI,q,0,.001,0),("MTLR",FRI,1,1,nextafter(.001,0),0)]
        a=author(data)
        assert a==independent(data[::-1])
        assert a["sign"]==(1 if q==1 else None)
        assert not a["right"]["enough"]


def test_match_and_drop():
    f=frame()
    f["quarter"]=1
    rows=[]
    for r in f.itertuples():
        for path in ("LO","HI","BOX","Q"):
            if getattr(r,"fill_"+path):
                rows.append((path,"R1" if r.den.year<2019 else "R2",r.ticker,r.den,1. if r.HA else .5))
    rank=pd.DataFrame(rows,columns=["path","part","ticker","vhod","value"])
    a,b=[match(f,rank,role) for role in ROLES]
    assert a==b
    assert a["W_R1"]["all"]["sign"]==1 and a["W_R1"]["2016"]["weight"]==0


@pytest.mark.parametrize("which,spare",[
    ("intact",True),("unknown",False),("after",True),("wait",False),("below",False),
    ("empty",True),("past",False),("gap",False),("short",False),("delayed",False)])
def test_distance(which,spare):
    data=day(skip=[24] if which=="unknown" else [26] if which=="delayed" else [],
             shift={25:1} if which=="delayed" else None)
    if which in ("wait","after","past"):
        data.loc[{"wait":24,"past":14,"after":25}[which],"high"]=100.
    if which in ("below","gap","short"):
        p={"below":100,"gap":101,"short":99.9375}[which]
        data.loc[25,["open","high"]]=p
    if which=="empty":
        data.loc[24,"volume"]=0.
    one=[]
    for role in ROLES:
        source={t:dict(bars=data) for t in SYMBOLS}
        base=generate(role,source,[FRI])
        e=route(base,"A",None)
        x,m=execute(role,source,e)
        row=next(m["campaigns"].itertuples())
        out=extract(row,next(base["opportunities"].itertuples()),"A",data,role)
        assert out[-1]==spare
        one.append(out)
    assert one[0]==one[1]


def test_pairs():
    data=[]
    for i,name in enumerate(("A","HA")):
        for j in range(3):
            date=FRI+pd.Timedelta(days=j)
            data.append(dict(path=name,ticker="MTLR",den=date,part="R1",source_id=str(j),
                    entry_bar=j,entered=date,P=1.,net=.1/(i+1),spare=True,clean=j<2,
                    sold_at=date+pd.Timedelta(minutes=2+i*(j>0)),marked=(j==2)))
    f=pd.DataFrame(data,columns=COLUMNS)
    one,two=[direct(f,r) for r in ROLES]
    assert one==two
    stats=one[1]
    assert stats["early"]["A_R1"]["all"]["net"]==.05
    assert stats["early"]["A_R1"]["prefix"]["count"]==3
    assert stats["margin"]["A_R1"]["all"]["net"]==.2
    f.loc[4,"entry_bar"]=99
    with pytest.raises(ValueError):
        direct(f,"author")
