"""Artificial four-way rows and an X comparison with opposite part signs."""
import pandas as pd
import pytest
from published505_02 import check_schema,scope,concentration,PARTS,PREFIXES,EXTRA


def fake():
    _,schema=scope()
    t={k:pd.DataFrame(columns=s["columns"]) for k,s in schema.items()}
    keys=schema["support"]["columns"][:-14]
    rows=[dict(book=p+b,part=r,sides=4,label=b,common=0,weight=0,status="INSUFFICIENT",
               **{k:0 for k in keys if k.startswith("matched")})
          for p in PREFIXES for b in ("C_XX","C_YY") for r in PARTS]
    t["support"]=pd.DataFrame(rows,columns=keys)
    return t,schema


def test_absent_columns():
    t,s=fake()
    check_schema(t,s)
    assert all(c not in t["support"] for c in EXTRA)
    assert t["support"].contrast.isna().all()


@pytest.mark.parametrize("column",["weight","common","matched0_dates","matched3_n","matched2_tickers",
    "sign","agreement","exact","means","contrast","initial1","sides","part","book"])
def test_nonempty(column):
    t,s=fake()
    t["support"].loc[2,column]=1
    with pytest.raises(ValueError):
        check_schema(t,s)


@pytest.mark.parametrize("name,col",[("support","initial0"),("support","contrasts"),("clock","x"),
                                     ("exclusions","means")])
def test_other_missing(name,col):
    t,s=fake()
    t[name]=t[name].drop(columns=col)
    with pytest.raises(ValueError):
        check_schema(t,s)


def test_other_order():
    t,s=fake()
    t["support"]=t["support"].iloc[:,::-1]
    with pytest.raises(ValueError):
        check_schema(t,s)


def test_signs_and_fee():
    rows=[]
    clocks=[]
    for pre in PREFIXES:
        for b in ("N","C"):
            a=int(b=="C")
            for y in (2015,2016,2019):
                x=a*(1 if y<=2018 else -3)
                for tic in ("MTLR","other"):
                    rows.append(dict(book=pre+b,year=str(y),t=tic,fee=a,buy=2*a,rf=0,xs=x,net=x))
            for part in PARTS:
                m=(4 if part=="R1" else 2)*a
                x=(4 if part=="R1" else -6)*a
                clocks.append(dict(book=pre+b,part=part,fee=m,n=2*m,funding=0,x=x,net=x))
    t={"ticker_year":pd.DataFrame(rows),"clock":pd.DataFrame(clocks)}
    out=concentration(t)["rows"]
    for book in ("C","E_C"):
        q=out[book]
        assert q["R"]["signs"]==[-1,-1] and q["R1"]["signs"]==[1,1]
        assert q["R"]["fee_share"]==1/3 and q["R1"]["fee_share"]==.5
        assert q["R2"]["fee_share"] is None
    t["clock"].loc[2,"x"]=2
    with pytest.raises(ValueError):
        concentration(t)
