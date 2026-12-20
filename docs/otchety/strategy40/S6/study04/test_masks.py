"""Artificial tests independent of all portfolios."""
import pytest
from masks_s604 import adjust,EXPECTED,FAMILIES


def fixture():
    rows=[]
    for a,b in EXPECTED:
        for part in ("R1","R2"):
            row=dict(a=a,b=b,part=part)
            for tag,size in FAMILIES:
                for axis in ("X","K"):
                    key=axis+"_"+tag
                    row[key+"_n"]=(8 if part=="R1" else 16) if tag=="B7" else 4
                    row[key+"_nmax"]=size
            rows.append(row)
    return rows


def test_half_count():
    result=adjust(fixture(),1)
    assert len(result)==200
    assert {r["rank"] for r in result}==set(range(1,101))
    assert all(r["holm"]==r["size"]==r["nmax"] and r["adjusted"]==r["n"] for r in result)
    assert all(r["adjusted"]==r["size"] for r in adjust(fixture(),20744))


@pytest.mark.parametrize("key,value",[("X_B7_n",4),("K_B7_n",9),("X_B4_n",0),
                                       ("K_B4_nmax",3),("X_B7_nmax",129)])
def test_bad_masks(key,value):
    items=fixture()
    items[0][key]=value
    with pytest.raises(ValueError):
        adjust(items,20744)


@pytest.mark.parametrize("n",[0,-1,None,1.,True])
def test_bad_n(n):
    with pytest.raises(ValueError):
        adjust(fixture(),n)
