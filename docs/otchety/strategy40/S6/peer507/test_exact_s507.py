"""Twenty matched days spread over five names plus unmatched and empty groups."""
from fractions import Fraction as Q
import json
import pytest
import exact_s507 as e

NAMES={"T"+str(i) for i in range(17)}
COST=Q(1,1000)


def fixture(n=5,orientation=1):
    rows=[]
    for i in range(n):
        for s in (0,1):
            money=Q(2*s-1,2000)
            values=(money,money,orientation*money,money+COST,COST,COST/10,money-COST/10)
            rows.append(e.Cell("T"+str(i),2018,False,4,0,s,4+s,4,values))
    return rows


def summary(rows):
    names={x.ticker for x in rows}
    counts=len(names)
    common=counts
    mass=4*common
    r=dict(cells=counts,common=common,weight=mass,part="R1",label="A_J",book="A_J")
    for s in range(2):
        for level in ("raw","matched"):
            p=level+str(s)
            r[p+"_n"]=counts*(4+s)
            r[p+"_tickers"]=counts
            r[p+"_dates"]=counts*(4+s)
    r["status"]="SUPPORTED" if counts>=5 else "INSUFFICIENT"
    if not mass:
        return {**r,**dict.fromkeys(e.MISSING,None)}
    means=[next(x.means[:3] for x in rows if x.side==s) for s in range(2)]
    diffs=[b-a for a,b in zip(*means)]
    signs=[e.sign(q) for q in diffs]
    proof=dict(agreement=signs[0]==signs[1]==signs[2],signs=signs,
               ratios=[[str(q.numerator),str(q.denominator)] for q in diffs])
    r.update(means=json.dumps([[str(q) for q in side] for side in means]),
             prefix=json.dumps(["0","0"]),within=json.dumps([str(a[1]-a[2]) for a in means]),
             contrasts=json.dumps([proof]),contrast=float(diffs[0]),sign=signs[0],
             fresh=signs[1],exact=signs[2],agreement=proof["agreement"])
    return r


def exclude(rows):
    return [dict(excluded=k,**summary([x for x in rows if x.ticker!=k and str(x.year)!=k]))
            for k in sorted(NAMES|{"2015","2016","2017","2018"})]


def encoded(rows):
    data=[]
    for x in rows:
        rec=dict(ticker=x.ticker,year=x.year,side=x.side,early=x.early,j=x.j,length=x.length,
                 opposite=5-x.side,n=x.n,mass=x.mass,weight=str(Q(x.mass,x.n)))
        for k,q in zip(e.CASH,x.means):
            rec["sums_"+k]=str(q*x.n*e.WEIGHT)
            rec["mean_"+k]=str(q)
            rec["contribution_"+k]=str(q*2/len(rows))
        data.append(rec)
    return data


@pytest.mark.parametrize("names",[0,1,4,5,6])
@pytest.mark.parametrize("last",[-1,0,1])
def test_exact(names,last):
    rows=fixture(names,last)
    ref=summary(rows)
    assert e.reconstruct(encoded(rows),ref,NAMES)==rows
    out=e.omissions(ref,exclude(rows),rows,NAMES)
    assert out[0]==4*names
    assert out[-1]==Q(names*last,250)
    if names:
        assert ref["agreement"]==(last==1)
    else:
        assert e.read_means(ref) is None


@pytest.mark.parametrize("k,v",[
    ("n",2),("mass",3),("weight","3/4"),("opposite",3),("sums_money","0"),("mean_fee","0"),
    ("contribution_gross","0"),("year",2019),("ticker","ZZZ"),("side",True),
    ("j",0),("early",0),("length",3),("sums_exact",123),("sums_fresh","1/1")])
def test_damage(k,v):
    rows=fixture()
    out=encoded(rows)
    out[0][k]=v
    with pytest.raises(ValueError):
        e.reconstruct(out,summary(rows),NAMES)


@pytest.mark.parametrize("k,v",[
    ("matched0_dates",19),("matched1_tickers",3),("matched1_n",24),("raw0_n",21),
    ("status","INSUFFICIENT"),("common",3),("cells",7),("weight",19),("agreement",1),
    ("prefix",'["0","1"]'),("within",'["0","1"]'),("contrast",0.0),("sign",-1),
    ("fresh",True),("exact",0),("contrasts","[]"),("means","[]")])
def test_signed_fields(k,v):
    rows=fixture()
    with pytest.raises(ValueError):
        e.check_exclusion({**summary(rows),k:v},rows)


@pytest.mark.parametrize("key",e.MISSING)
def test_empty(key):
    with pytest.raises(ValueError):
        e.read_means({**summary([]),key:0})


def test_lost_cells():
    x,y=fixture(1)
    data=encoded([x,y])[:1]
    row=data[0]
    row.update(opposite=0,mass=0,weight="0")
    for k in e.CASH:
        row["contribution_"+k]=None
    left=e.reconstruct(data,summary([]),NAMES)
    assert e.side(left,0,"kept")==e.side(left,0,"weighted")==e.side(left,1,"before")== (0,0,0,None)
    assert e.side(left,0,"lost")==(4,1,4,x.means)
    row["contribution_money"]="0"
    with pytest.raises(ValueError):
        e.reconstruct(data,summary([]),NAMES)


def test_coarse():
    x,y=fixture(1)
    cells=[x,y,x._replace(year=2017,n=5),y._replace(year=2017,n=4)]
    raw=[dict(ticker=x.ticker,early=False,side=s,total=9,common=9,excluded=0) for s in range(2)]
    assert e.coarse(raw,cells)==9
    assert sum(a.mass for a in cells if a.side==0)==8
    raw[0]["common"]=8
    with pytest.raises(ValueError):
        e.coarse(raw,cells)


@pytest.mark.parametrize("k,v",[("n",123),("tickers",2),("dates",0),("mass",0),("net_mass",2),
                                  ("nominal_money","0"),("net",0.),("nominal_x",None)])
def test_shapes(k,v):
    cells=fixture()
    out=[]
    for stage in e.STAGES:
        for i in range(2):
            n,t,m,means=e.side(cells,i,stage)
            r=dict(stage=stage,side=i,n=n,tickers=t,dates=n,mass=m,net_mass=m,
                   net=float(means[0]*e.WEIGHT) if m else None)
            for j,f in enumerate(e.CASH):
                r["nominal_"+f]=str(means[j]) if m else None
            out.append(r)
    e.shapes(out,cells)
    out[-1][k]=v
    with pytest.raises(ValueError):
        e.shapes(out,cells)
