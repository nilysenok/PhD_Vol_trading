"""Negative and equality cases for saved-aggregate checks, using invented rows only."""
import pytest
from peer6_totals_s607 import D,integer,greater,one,matching,total,sign,PRIMARY,PAIRS,EXTRA,CONDITIONAL,TICKERS
from fractions import Fraction


@pytest.mark.parametrize("bad",["", "0.1","1.99","-1","null","NaN","Inf","Infinity","-Infinity","129"])
def test_integer(bad):
    with pytest.raises((ValueError,ArithmeticError)):
        integer(bad,0,128)


@pytest.mark.parametrize("value",["0","1.0","128.0","1.2800e2"])
def test_count(value):
    assert integer(value,0,128)==int(D(value))


@pytest.mark.parametrize("x",[-2,-1,0,1,2])
@pytest.mark.parametrize("y",[-2,-1,0,1,2])
def test_greater(x,y):
    assert greater((x,4),(y,16))==(D(x)/2>D(y)/4)
    assert not greater((x,4),(2*x,16))
    assert greater((x,4),(0,0))==(x>0)
    assert greater((0,0),(x,4))==(x<0)


def test_keys():
    data=[dict(a="A",control="AP",b="0.001"),dict(a="A",control="AS",b="-0.001")]
    assert total(data,"b")==0 and D(one(data,a="A",control="AS")["b"])<0
    with pytest.raises(ValueError):
        one(data,a="A")
    assert len(set(TICKERS))==17
    assert len(set(PAIRS))==25 and len(set(EXTRA+PAIRS))==41
    assert len(set(CONDITIONAL)&set(PAIRS))==12


def test_index_rebuilt():
    from peer6_totals_s607 import Index
    rows=[dict(path="C",n="1"),dict(path="C",n="2")]
    assert len(matching(Index(rows),path="C"))==2
    rows[0]["path"]="B"
    assert one(Index(rows),path="C",n=2)==rows[1]
    with pytest.raises(ValueError):
        one(Index(rows),n="3")


from copy import deepcopy
import pytest
from peer6_totals_s607 import PAIRS,EXTRA
from peer6_totals_s607 import inventory,NAMES


def example():
    names=("REF Q AS AU AL AP A BH BL B CO CH C E_Q E_AS E_AU E_AL E_AP E_A E_BH E_BL E_B E_CO E_CH E_C").split()
    periods=[dict(i=str(i),p=n) for i,n in enumerate(names)]
    rows=[dict(a=str(names.index(a)),b=str(names.index(b)),p=str(p),kind=k)
          for a,b in PAIRS+EXTRA for k in "same entry only_a only_b exit".split() for p in (1,5,10)]
    rows.sort(key=lambda r:(int(r["a"]),int(r["b"]),int(r["p"]),r["kind"]))
    return dict(scores=[dict(p=p,view="primary") for p in names],ticker_year=deepcopy(periods),
                ticker_quarter=deepcopy(periods),drawdown=periods,V=rows,
                S=[dict(i=str(i),p=str(p)) for i in range(25) for p in (1,5,10)])


def test_matrix():
    d=example()
    assert NAMES[23:]==("E_CH","E_C")
    inventory(d)
    assert len(d["V"])==615 and sum(r["a"]=="24" and r["b"]=="23" for r in d["V"])==15


@pytest.mark.parametrize("table",["V","S","scores"])
@pytest.mark.parametrize("case",["drop","extra","swap","duplicate"])
def test_order(table,case):
    d=example()
    v=d[table]
    if case=="drop":
        v.pop(-2)
    if case=="extra":
        v.append(v[-1])
    if case=="swap":
        v[-2],v[-1]=v[-1],v[-2]
    if case=="duplicate":
        v[-2]=v[-1]
    with pytest.raises(ValueError):
        inventory(d)


@pytest.mark.parametrize("table",["ticker_quarter","drawdown","ticker_year"])
def test_mixed_id(table):
    d=example()
    d[table][24]["p"]="E_CH"
    with pytest.raises(ValueError,match=table):
        inventory(d)


def outcome(left,right,mass):
    from peer6_axes_s607 import MEASURES
    r=dict(weight=str(mass),stable="True" if mass else "")
    for name in MEASURES:
        def mean(v):
            return str(float(10000*v/mass)) if mass else ""
        r.update({name:mean(left-right),name+"_left":str(left),name+"_right":str(right),
                  name+"_m1":mean(left),name+"_m2":mean(right),name+"_upper":mean(abs(left-right)),
                  name+"_sign":str(sign(left-right)) if mass else "",name+"_positive_mass":str(int(left>right))})
    return r


@pytest.mark.parametrize("x,y,w",[(0,0,0),(0,0,1),(-1,1,7),(3,-1,18),(Fraction(1,7),Fraction(1,8),43),
                  (Fraction(1)+Fraction(1,2**80),Fraction(1),5)])
def test_fraction(x,y,w):
    from peer6_axes_s607 import point
    r=outcome(x,y,w)
    assert point(r)["exact"]==(x,y)
    for k in ("original","exact_sign","fresh_m1","original_m2","exact_left","original_right",
              "stable","exact_positive_mass","fresh_upper"):
        with pytest.raises((ArithmeticError,ValueError)):
            point({**r,k:"-99"})


def test_tickers_and_years():
    from peer6_axes_s607 import removals
    years=list(range(2019,2022))
    names=["all",*TICKERS,*map(str,years)]
    rows=[dict(omission=k,**outcome(*(
        (17,0,17) if k=="all" else (16,0,16) if k in TICKERS else (9,0,9)))) for k in names]
    assert len(removals(rows,years))==21
    for i,wrong in ((1,(15,0,15)),(2,(15,0,16)),(3,(16,1,16)),(-1,(17,0,17))):
        bad=rows.copy()
        bad[i]=dict(omission=names[i],**outcome(*wrong))
        with pytest.raises(ValueError):
            removals(bad,years)


def test_empty_group():
    from peer6_axes_s607 import partition
    kw=dict(a="A",control="AP",part="R1")
    key=dict(**kw,stage="weighted",side="left")
    group=dict(**key,mass="0",buys="0",net="",move="",**{str(i):"" for i in range(6)})
    data=dict(boundaries=[dict(tag=k,**group) for k in ["free","blocked","same_buy","no_buy"]],
              distribution=[dict(**key,field=str(i),mean="",q10="",q50="",q90="") for i in range(6)])
    partition(data,kw,group,lambda x,y: None)
    data["boundaries"][0]["net"]="0"
    with pytest.raises(ValueError):
        partition(data,kw,group,lambda x,y: None)


def fabricated(rows):
    """Complete an invented empty-day example with a closed set of comparison keys."""
    import itertools
    import pandas as pd
    import peer6_totals_s607 as review
    from peer6_axes_s607 import OUTCOMES
    groups={(a,b,p,g) for a,b in PAIRS for p in review.BOTH for g in
            (["added"] if b=="REF" else ["both","right","bought_inside","bought_right"])}
    groups|={(a,b,p,"D_"+s) for a,b in CONDITIONAL for p in review.BOTH for s in ("left","right")}
    groups|={(a,"TIME",p,"prompt") for a,b in PAIRS for p in review.BOTH}
    rows["support"]=pd.DataFrame([dict(center=a,control=b,part=part,group=g,status="INSUFFICIENT",
                               keys=0,dates=0,tickers=0) for a,b,part,g in sorted(groups)])
    rows["scores"]=pd.DataFrame([dict(p=k,view="primary" if k!="CTRL" else v,mera=0,sharpe_ew=0,
                                **{str(i):0 for i in range(2015,2022)}) for k,v in
                                [(x,"primary") for x in NAMES]+[("CTRL",v) for v in ("1","2","3","normalized_cut_fullraw")]])
    for tag in ("state","execution","time"):
        data=rows[tag]
        for r in rows["funnel"].itertuples():
            if r.stage=="right" and r.n:
                ids=data.index[(data.path==r.path)&(data.session=="DAY")&(data.part==r.part)]
                data.loc[ids[0],"allowed"]=r.n
    checks=[]
    w=[]
    for a,b in PAIRS:
        for p in review.BOTH:
            for k in ("X","K"):
                checks.append((a[-1],f"S6-07:{a}~{b}:{p}:{k}",False))
            if b=="REF":
                checks.append((a[-1],f"{a}:{p}:vs_REF",False))
            if b in ("Q","E_Q"):
                for k in ("day_net","day_X","prompt_net","prompt_X"):
                    checks.append((a[-1],f"{a}:{p}:{k}",False))
            if (a,b) not in CONDITIONAL:
                continue
            for tag in OUTCOMES:
                checks.append((a[-1],f"D_{tag}:{a}~{b}:{p}",None))
                years=list(range(2015,2019) if p=="R1" else range(2019,2022))
                for key in ["all",*TICKERS,*map(str,years)]:
                    kw={k:0 for k in "cells left_buys right_buys left_papers right_papers left_dates right_dates".split()}
                    w.append(dict(a=a,control=b,part=p,axis=tag,omission=key,**kw,**outcome(0,0,0)))
    rows["sensitivity"]=pd.DataFrame(w)
    rows["tests"]=pd.DataFrame([dict(center=x,key=k,passed=s,stage="INSUFFICIENT",
                 missing=102 if x=="A" else 70,unstable=0) for x,k,s in checks])
    rows["drawdown"]=pd.DataFrame([dict(i=i,p=v) for i,v in enumerate(NAMES)])
    rows["S"]=pd.DataFrame([dict(i=i,p=p,k=0,top=0,removed=0) for i in range(25) for p in (1,5,10)])
    rows["V"]=pd.DataFrame([dict(**r,out_a=0,out_b=0,both=0,k_a=0,k_b=0,net_a=0,net_b=0) for r in example()["V"]])
    rows["C"]=pd.DataFrame([dict(i=i,period=p,net=0,fee=0,xs=0) for i in range(25) for p in ("R",*range(2015,2022))])
    grid=[(i,j,part) for i,j in itertools.combinations(range(25),2) for part in ("R","R1","R2")]
    rows["O"]=pd.DataFrame([dict(i=i,j=j,part=p,dates=0,keys=0,losses=0,loss_dates=0,loss_i=0,loss_j=0)
                             for i,j,p in grid])
    rows["P"]=pd.DataFrame([dict(i=i,j=j,part=p,field=f,n=0,loss=0) for i,j,p in grid
                             for f in "gn gi b dv fee net xs common overlap".split()])
    return {name:t.to_csv(index=False) for name,t in rows.items()}


def test_complete_mock(monkeypatch):
    import peer6_sample_s607 as m
    import test_aggregate_s607 as source
    old=source.summary.summarize
    payload={}
    def receive(*args):
        t=old(*args)
        payload.update(fabricated(dict(t)))
        return t
    monkeypatch.setattr(source.summary,"summarize",receive)
    source.test_no_trades(monkeypatch)
    assert len(payload)==51
    rec=m.attempt(payload)
    assert len(rec["blocked"])==19 and rec["checks"]>10000


@pytest.mark.parametrize("bad",["matrix","matrix_02","analysis","R","author_01","../S5","cash"])
def test_not_artificial(monkeypatch,bad):
    import peer6_sample_s607 as m
    monkeypatch.setattr(m,"checked_bytes",lambda p:pytest.fail("unexpected read"))
    with pytest.raises(Exception,match="artificial pair only"):
        m.sample(bad,{},None,None)


@pytest.mark.parametrize("defect",["","hash","283","input","parquet","bytes","csv","rows"])
def test_memory_only(monkeypatch,defect):
    import peer6_sample_s607 as m
    import pandas as pd
    import json
    from verify_samples import ALL
    seen=[]
    inv={str(i):m.sha(str(i).encode()) for i in range(283)}
    if defect=="283":
        inv.pop("12")
    wave=b"\n".join(json.dumps(r).encode() for r in (
        dict(event="START",kind="cash"),dict(event="PUBLISHED",role="author",inventory=inv),
        dict(event="PASS",history=0)))
    def get(f):
        if f.name=="wave.jsonl":
            return wave
        seen.append(f)
        assert f.parent.name=="author"
        return b"bad" if defect=="input" else f.name.encode()
    monkeypatch.setattr(m,"checked_bytes",get)
    monkeypatch.setattr(m,"WAVES",dict(cash_01=m.sha(wave) if defect!="hash" else "0"*64))
    monkeypatch.setattr(m,"select",lambda x:x)
    sealed=m.sha(str(sorted(inv.items())).encode())
    tab=pd.DataFrame(dict(s=["abc"]))
    blob=tab.to_parquet(index=False,compression="zstd")
    old=dict(used=(len(blob)+4096)*16+1048576,
             files=dict.fromkeys(m.KEYS,m.sha(blob) if defect!="parquet" else "9"*64))
    def produce(role,base,subset,emit):
        assert len(seen)==283 and role=="author"
        return dict.fromkeys(m.KEYS,tab)
    monkeypatch.setattr(m,"measure",produce)
    monkeypatch.setattr(m,"summarize",lambda *a:dict.fromkeys(ALL,tab))
    csv=tab.to_csv(index=False).encode()
    report={k:dict(rows=1,bytes=len(csv),sha=m.sha(csv)) for k in ALL}
    key={"csv":"sha","bytes":"bytes","rows":"rows"}.get(defect)
    if key:
        report["O"][key]=0
    go=lambda:m.sample("cash_01",({"author":sealed},report),old,lambda *a,**kw:None)
    if defect:
        with pytest.raises(Exception,match="fixture|subset|hash before reading|16 tables|CSV summaries"):
            go()
    else:
        cost,total,bodies=go()
        assert cost==old["used"] and total<m.LIMIT and set(bodies)==ALL
