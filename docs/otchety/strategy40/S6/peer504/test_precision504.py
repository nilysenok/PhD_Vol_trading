"""Independent constructed ratios including signed zero and gaps in support."""
from fractions import Fraction
import pytest
from precision504 import direction,process
from cash504 import signs


def record(n=20,raw=Fraction(1,2**70),fresh=Fraction(),exact=Fraction()):
    r=dict(weight=n,cells=2,common=1 if n else 0,status="SUPPORTED" if n>=20 else "INSUFFICIENT")
    for side in ("yes_","no_"):
        for tag in ("raw_","matched_"):
            for k,value in (("n",n),("dates",n),("tickers",min(5,n))):
                r[side+tag+k]=value
        r[side+"loss"]=0 if n else None
    r["agreement"]=direction(raw)==direction(fresh)==direction(exact)
    r["contrast"]=float(raw) if n else None
    for p,v in (("",raw),("fresh_",fresh),("exact_",exact)):
        r[p+"sign"]=direction(v) if n else None
        r[p+"num"]=str(v.numerator) if n else None
        r[p+"den"]=str(v.denominator) if n else None
    for tag,v in (("prefix",raw-fresh),("within",fresh-exact)):
        r[tag+"_yes"]=str(v) if n else None
        r[tag+"_no"]="0" if n else None
    return r


@pytest.mark.parametrize("cut",[1,19,20,47])
def test_subthreshold(cut):
    assert process(record(n=cut))==(Fraction(1,2**70),0,0)


@pytest.mark.parametrize("variant",[Fraction(1,7),0,-Fraction(1,7)])
def test_residual(variant):
    assert process(record(raw=variant,fresh=variant,exact=variant))==(variant,)*3


def test_missing():
    assert process(record(n=0)) is None
    with pytest.raises(ValueError):
        process(dict(record(n=0),contrast=0))


@pytest.mark.parametrize("key,value",[("sign",0),("num","01"),("den","-1"),("exact_den","2"),
          ("weight",0),("weight",21),("common",0),("yes_loss",.1),("no_matched_dates",19),
          ("prefix_yes","0"),("within_no","1/9"),("agreement",True),("status","INSUFFICIENT")])
def test_mismatch(key,value):
    r=record()
    r[key]=value
    with pytest.raises(ValueError):
        process(r)


@pytest.mark.parametrize("size",[16,128])
def test_masks(size):
    z=signs([[0]*7,[1]*7], [1]*7,size)
    assert z[0]==(size,size,0.)
    assert z[1]==(1,1,1.)
