"""Invented index keys, independent of all market and artificial projection data."""
from copy import deepcopy
import pytest
from check_totals import PAIRS,EXTRA
from check_totals02 import inventory,NAMES


def example():
    names=("REF Q T RH Z AD A BZ B CP CF CU C E_Q E_T E_RH E_Z E_AD E_A E_BZ E_B E_CP E_CF E_CU E_C").split()
    periods=[dict(i=str(i),p=n) for i,n in enumerate(names)]
    rows=[dict(a=str(names.index(a)),b=str(names.index(b)),p=str(p),kind=k)
          for a,b in PAIRS+EXTRA for k in "same entry only_a only_b exit".split() for p in (1,5,10)]
    rows.sort(key=lambda r:(int(r["a"]),int(r["b"]),int(r["p"]),r["kind"]))
    return dict(scores=[dict(p=p,view="primary") for p in names],ticker_year=deepcopy(periods),
                ticker_quarter=deepcopy(periods),drawdown=periods,V=rows,
                S=[dict(i=str(i),p=str(p)) for i in range(25) for p in (1,5,10)])


def test_matrix():
    d=example()
    assert NAMES[23:]==("E_CU","E_C")
    inventory(d)
    assert len(d["V"])==645 and sum(r["a"]=="24" and r["b"]=="23" for r in d["V"])==15


@pytest.mark.parametrize("table",["V","S","scores"])
@pytest.mark.parametrize("case",["drop","extra","swap","duplicate"])
def test_keys(table,case):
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
    d[table][24]["p"]="E_CU"
    with pytest.raises(ValueError,match=table):
        inventory(d)
