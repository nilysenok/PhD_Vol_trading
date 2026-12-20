"""Pure examples. No receipt or aggregate is opened."""
import json
from fractions import Fraction as Q
import pytest
import published506 as pub
from check506 import Check,means,shape,verdict,power,cash_ok,NOMINAL,NONE
from cash506 import search


def row(z=1):
    r=dict(weight=z,sides=2,status="SUPPORTED" if z else "INSUFFICIENT")
    for x in ("0","1"):
        r["raw"+x+"_n"]=50
        for k,n in (("n",40),("dates",20),("tickers",5)):
            r["matched"+x+"_"+k]=z*n
    if not z:
        return {**r,**dict.fromkeys(NONE)}
    m=[[0,0,0],["1/8","1/9","1/10"]]
    return dict(r,means=json.dumps(m),prefix='[0,"1/72"]',within='[0,"1/90"]',contrast=.125,sign=1,fresh=1,
                exact=1,agreement=True,contrasts=json.dumps([dict(ratios=[[1,8],[1,9],[1,10]],signs=[1]*3,
                agreement=True)]))


def test_both():
    assert power(row())==[0,Q(1,8)]
    assert power(row(0))==[None,None]
    r=row()
    r["matched1_dates"]=19
    r["status"]="INSUFFICIENT"
    assert power(r)==[0,Q(1,8)]


@pytest.mark.parametrize("k",NONE)
def test_empty(k):
    with pytest.raises(ValueError):
        means(dict(row(0),**{k:0}))


@pytest.mark.parametrize("k,x",[("prefix",'[0,0]'),("within",'[0,0]'),("agreement",False),("sign",-1),
                                  ("fresh",0),("exact",0),("contrast",0),("status","INSUFFICIENT")])
def test_mixed(k,x):
    with pytest.raises(ValueError):
        power(dict(row(),**{k:x}))


def test_weights():
    r=dict(weighted=True,n=42,mass=37,net=float(NOMINAL)*.01,first=.003,hour=.01,to_six=.013,
           wait_break=.004,confirm=.002,to_twelve=.019,gap=-.003,pre_open=0.,queue=.001,before=.017,
           abs_gap=25.,signed_gap=20.)
    r.update({k+"_mass":37 for k in list(r)})
    shape(r,42,37,Q(1,100),Check())
    with pytest.raises(ValueError):
        shape(dict(r,net=.01),42,37,Q(1,100),Check())
    shape(dict(n=0,mass=0,net=None,net_mass=0),0,0,None,Check())


@pytest.mark.parametrize("n", [0,1,-1])
def test_verdict(n):
    x=dict(status="SUPPORTED",sign=n,agreement=False)
    assert verdict([x,row(0)])==("REJECT" if n<=0 else "INSUFFICIENT")
    assert verdict([x])==("REJECT" if n<=0 else "UNSTABLE")
    assert verdict([row()])=="POSITIVE"
    assert cash_ok(dict(net=1,xs=1,clean=1,k=n))==(n>=0)
    assert not cash_ok(dict(net=0,xs=1,clean=1,k=n))


@pytest.mark.parametrize("k,x",[("N",20977),("masks",127),("binary",18),("binary",20),("search",0),("n",0)])
def test_adjustment(k,x):
    r=dict(N=pub.N,n=1,masks=128,binary=19,search=1)
    search(r)
    with pytest.raises(ValueError):
        search(dict(r,**{k:x}))


def test_layout():
    b=b'{"columns":["x"],"rows":1}\n[[null]]\n'
    meta=dict(rows=1,bytes=len(b),sha=pub.sha(b))
    assert pub.unpack(b,meta)==[dict(x=None)]
    with pytest.raises(ValueError):
        pub.unpack(b.replace(b'null',b'0.00'),meta)
    with pytest.raises(ValueError):
        pub.unpack(b,dict(meta,rows=2))


@pytest.mark.parametrize("x",['{"a":1,"a":2}','NaN','Infinity','1e400'])
def test_decode(x):
    with pytest.raises(ValueError):
        pub.decode(x)


@pytest.mark.parametrize("k,v",[("mode","matrix"),("N",20979),("calls",1),("method",""),("test",""),
                               ("decision","HOLD"),("trial","02"),("round","S505"),("count","")])
def test_scope(k,v):
    a=dict(event="START",calls=0,scope=dict(mode="R",N=pub.N,decision="GO",calls=0,count=pub.COUNT,
           round="S506",trial="01",method=pub.METHOD,test=pub.TRIAL,audit=64*"1",grant=64*"2"))
    b=dict(event="SUCCESS",calls=0,graph="AGREE",coordinates=0,edge_changes=0,files=dict.fromkeys(pub.NAMES),charged=10)
    pub.receipt(a,b)
    a["scope"][k]=v
    with pytest.raises(ValueError):
        pub.receipt(a,b)
