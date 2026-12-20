"""Invented names, denominators, masks and empty shapes. No disk reads."""
from fractions import Fraction as Q
import pytest
import model_s507 as m


def fake():
    keys={}
    headers={}
    for i,k in enumerate(sorted(m.COLUMNS),1):
        keys[k]=format(i,"064x")
        headers[keys[k]]=["field"]
    refs={}
    for i,(tag,n) in enumerate((("cash",5),("positive",61),("matrix",55))):
        key=keys["trades"] if not i else format(44+i,"064x")
        refs[tag]={**keys,"trades":key}
        headers[key]=["c"+str(i) for i in range(n)]
    return dict(event="SUCCESS",calls=0,tables=132,index=refs,columns=headers)


def test_sets():
    c=m.labels()
    assert len(c)==80 and sum(x["required"] for x in c.values())==56
    assert sum(17+len(m.PARTS[p]) for k,p in c)==1640
    assert c["E_A_R","R2"]["control"]=="E_AR"
    assert c["B_H","R1"]["control"]=="B"
    assert c["C_K","R1"]["required"] is False
    p,x,d=m.pairings()
    assert len(p)==25 and p<x<d and len(x)*6==246 and len(d)*3==186
    assert ("E_A","E_REF") in p and ("E_BR","E_B2") in x-p and ("E_BR","BR") in d-x
    assert len(m.BOOKS)==len(set(m.BOOKS))==26


def test_headers():
    assert len(m.layouts(fake())["matrix"])==44
    with pytest.raises(ValueError):
        m.verified_text(b"{}",b"wrong text")


@pytest.mark.parametrize("bad",["missing","short","duplicate","unseen","rename","interchange","count"])
def test_damage(bad):
    a=fake()
    row=a["index"]["cash"]
    if bad=="missing":
        del row["support"]
    if bad=="short":
        a["columns"][row["trades"]].pop()
    if bad=="duplicate":
        a["columns"][row["shapes"]]=["t","t"]
    if bad=="unseen":
        row["cells"]="x"*64
    if bad=="rename":
        row["x"]=row.pop("ticker_year")
    if bad=="interchange":
        row["timing"],row["moves"]=row["moves"],row["timing"]
        a["columns"][row["timing"]]=["other"]
    if bad=="count":
        a["tables"]-=1
    with pytest.raises(ValueError):
        m.layouts(a)


@pytest.mark.parametrize("v",[True,3.5,"1",float("inf"),None,-1,False])
def test_n(v):
    with pytest.raises(ValueError):
        m.natural(v)


@pytest.mark.parametrize("v",[1,"1/0","1/-2","0/17","1/1","2/4","01","nan","-0",True,0.5])
def test_ratios(v):
    with pytest.raises(ValueError):
        m.ratio(v)


@pytest.mark.parametrize("x",["0","1","-2","-5/24","1234/567"])
def test_reduced(x):
    assert m.ratio(x)==Q(x)


def test_masks():
    a={k:{y:0. for y in m.YEARS} for k in m.MAIN}
    z=m.tests(a,dict(R1=4,R2=3))
    assert len(z)==6 and all(q["n"]==q["nmax"]==n and q["observed"]==0. and q["holm"]==1.
                             and q["search"] is None for (k,n),q in z.items())
    # Constant positive per-date contributions. Only all-positive signs reach 1.
    b={k:{y:1. for y in m.YEARS} for k in m.MAIN}
    u=m.tests(b,dict(R1=4,R2=3),128)
    for (code,n),q in u.items():
        assert q["observed"]==1 and q["n"]==q["nmax"]==1 and q["holm"]==3/n
        assert q["binary"]==12 and q["search"]==1
    # In the middle grid only year 2018 and year 2019 matter.
    for y in m.YEARS:
        a["C"][y]=.25 if y in (2018,2019) else 0.
    z=m.tests(a,dict(R1=4,R2=3))
    assert z["C",16]["n"]==4 and z["C",128]["n"]==32
    assert z["C",16]["observed"]==.25/4
    assert z["A",128]["n"]==128


def test_masks_unequal():
    d={k:{y:(1 if k=="A" else 2 if k=="B" else -1.) for y in m.YEARS} for k in m.MAIN}
    q=m.tests(d,dict(R1=3,R2=5))
    assert all(1<=x["n"]<=x["nmax"]<=n for (k,n),x in q.items())
    d["B"].pop(2018)
    with pytest.raises(ValueError):
        m.tests(d,dict(R1=4,R2=3))


def test_priority():
    rows=[dict(status="SUPPORTED",sign=1,agreement=True)]
    assert m.status(rows)=="POSITIVE"
    rows.append(dict(status="SUPPORTED",sign=1,agreement=False))
    assert m.status(rows)=="UNSTABLE"
    rows.append(dict(status="INSUFFICIENT",sign=None,agreement=None))
    assert m.status(rows)=="INSUFFICIENT"
    rows.append(dict(status="SUPPORTED",sign=0,agreement=False))
    assert m.status(rows)=="REJECT"
