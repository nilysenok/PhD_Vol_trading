"""The nullable fields n and nmax are decimal strings in the published pairs CSV."""
from decimal import InvalidOperation
import pytest
from aggregate_s605 import PAIRS,BOTH
from report_exposure import whole,verify_counters


@pytest.mark.parametrize("value,n",[("120.0",120),("16.000",16),("1",1),("128.00",128)])
def test_good(value,n):
    assert whole(value,"B7")==n


@pytest.mark.parametrize("value",["",None,"0","-1","1.1","17","16.0000000000000000000001",
                                  "nan","inf","null","−1","four","1,0"])
def test_bad(value):
    with pytest.raises((ValueError,InvalidOperation)):
        whole(value,"B4")


def example():
    pairs=[]
    masks=[]
    for a,b in PAIRS+[("CG","CF")]:
        for part in BOTH:
            row=dict(a=a,b=b,part=part)
            for field in ("X","K"):
                for grid,n in (("B7","120"),("B4","8")):
                    ok=(a,b) in PAIRS
                    if ok:
                        masks.append(dict(a=a,b=b,part=part,metric=field,grid=grid,n=n,nmax=n))
                    for key in ("n","nmax"):
                        row["_".join((field,grid,key))]=n+".0" if ok else ""
            pairs.append(row)
    return dict(pairs=pairs,masks=masks)


def test_together():
    verify_counters(example())


@pytest.mark.parametrize("key,idx,field,value",[("masks",0,"n","8"),("pairs",0,"X_B4_nmax","12.0"),
                                                ("pairs",-1,"K_B7_n","8.0")])
def test_bad_join(key,idx,field,value):
    tables=example()
    tables[key][idx][field]=value
    with pytest.raises(ValueError):
        verify_counters(tables)
