"""Non-empty artificial matching, including change of sign after balancing visits."""
from collections import defaultdict
from fractions import Fraction
import pytest
import pandas as pd

from check503 import read_strata
from cash503 import Check
from paths503 import first
from support503 import validate
from test_peer503 import blank,cell


def filled():
    t=blank()
    for key in ("support","exclusions"):
        work=[]
        for r in t[key].to_dict("records"):
            base=r["book"].removeprefix("E_")
            if base.startswith("CP"):
                # Separate strata, so mass of the two orderings is 24+12 in both halves.
                if base=="CP_direct":
                    r.update(cell(Fraction(3,10000),24,6,6))
                elif base=="CP_reverse":
                    r.update(cell(Fraction(-5,10000),12,6,6))
                else:
                    r.update(cell(Fraction(1,30000),36,6,12))
            elif base=="B":
                r.update(cell(Fraction(1,20000),25,6,6))
            elif base=="B_visits":
                r.update(cell(Fraction(-5,20000),25,6,8))
            work.append(r)
        t[key]=pd.DataFrame(work)
    return t


def test_record_pool_is_positive_despite_negative_small_class():
    check=Check()
    result=read_strata(filled(),defaultdict(float),check)
    assert result["CP_R1"]["status"]=="SUPPORTED"
    assert result["CP_R1"]["bps"]==pytest.approx(1/3)
    assert result["CP_direct_R1"]["bps"]==pytest.approx(3.)
    assert result["E_CP_reverse_R1"]["bps"]==pytest.approx(-5.)
    assert not result["E_CP_R1"]["complete"]
    assert result["B_R2"]["bps"]>0>result["B_visits_R2"]["bps"]


def test_omitted_axis_invalid_exact_fraction():
    t=filled()
    q=t["exclusions"]
    q.loc[(q.book=="CP_reverse")&(q.part=="R2")&(q.excluded=="2020"),"den"]="1000"
    with pytest.raises(ValueError,match="sign"):
        read_strata(t,defaultdict(float),Check())


def test_empty_is_not_cancellation():
    zero=cell()
    assert validate(zero)==0
    assert validate(cell(n=0,count=0,parties=0)) is None


def test_later_breakout_requires_first():
    t=blank()
    w=t["windows"]
    w.loc[(w.t==20)&(w.part=="R2"),"state"]="LATER_Q"
    with pytest.raises(ValueError,match="later Q"):
        first(t)


def test_wrong_first_window():
    t=blank()
    w=t["windows"]
    w.loc[(w.t==10)&(w.part=="R2"),"state"]="Q"
    with pytest.raises(ValueError,match="first Q"):
        first(t)
