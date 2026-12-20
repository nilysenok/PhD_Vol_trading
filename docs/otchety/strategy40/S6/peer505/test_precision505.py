"""Empty groups, pure interactions, sign reversals and corruption."""
import pytest
import json
from fractions import Fraction as Q
from precision505 import contrasts,process,direction


@pytest.mark.parametrize("top,sign",[(6,-1),(9,0),(10,1)])
def test_interaction(top,sign):
    v=contrasts([0,4,5,top])
    assert min(v[:3])>0 and direction(v[-1])==sign


def row(tops=(9,9,10),w=20):
    record=dict(sides=4,label="C_XX",book="C_XX",combined=False,status="SUPPORTED" if w>=20 else "INSUFFICIENT",
                cells=1,common=int(bool(w)),weight=w)
    cells=[(0,)*3,(4,)*3,(5,)*3,tops]
    for i in range(4):
        for v in ("raw","matched"):
            record[v+str(i)+"_dates"]=record[v+str(i)+"_n"]=w
            record[v+str(i)+"_tickers"]=5 if w else 0
    values=[]
    for group in zip(*(contrasts(v) for v in zip(*cells))):
        signs=list(map(direction,group))
        values.append(dict(ratios=[[str(k),"1"] for k in group],signs=signs,agreement=len(set(signs))==1))
    first=values[0]["signs"]
    record.update(means=json.dumps([list(map(str,g)) for g in cells]),contrasts=json.dumps(values),
                  prefix=json.dumps([str(x-y) for x,y,z in cells]),within=json.dumps([str(y-z) for x,y,z in cells]),
                  contrast=float(tops[0]-4),sign=first[0],fresh=first[1],exact=first[2],
                  agreement=all(x["agreement"] for x in values))
    return record


def test_sign():
    z=row()
    assert process(z)[-1]==(Q(0),Q(0),Q(1))
    assert not z["agreement"] and z["sign"]==1
    assert process(row(w=19))==process(z)
    z["agreement"]=True
    with pytest.raises(ValueError):
        process(z)


def test_no_measurement():
    z=row(w=0)
    z.update({k:None for k in ("means","contrasts","prefix","within","contrast","sign","exact","fresh","agreement")})
    assert not process(z)
    with pytest.raises(ValueError):
        process(dict(z,sign=0))


@pytest.mark.parametrize("key,value",[("contrast",2),("status","INSUFFICIENT"),("weight",21),
       ("sign",-1),("sides",2),("within","[0,0,0,0]"),("prefix","[1,2,3,4]")])
def test_bad_row(key,value):
    with pytest.raises(ValueError):
        process(dict(row(),**{key:value}))
