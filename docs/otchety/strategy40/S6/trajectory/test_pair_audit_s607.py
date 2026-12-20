"""Audit arithmetic on invented scalar rows. Neither wave nor audit entry point is called."""
from collections import Counter
from fractions import Fraction
import pytest
from matched_s607 import summary
from pair_audit_s607 import estimate
from fixture_s607 import DAY


@pytest.mark.parametrize("role",["author","independent"])
@pytest.mark.parametrize("sizes",[(0,0),(1,0),(0,1),(3,2),(5,7)])
def test_two_outcomes(role,sizes):
    rows=[]
    cells={"k":[[],[]]}
    for side,n in enumerate(sizes):
        for j in range(n):
            x=Fraction(j+side,16)
            y=Fraction(1-side,32)
            rows.append(("AFLT",DAY,1,side,float(x),float(x),x,(),float(y),float(y),y))
            cells["k"][side].append((x,x,x,y,y,y))
    rec=summary(rows,role)
    counts={"net":Counter(),"move":Counter()}
    estimate(cells,rec,counts)
    assert counts["move"]["plus" if min(sizes) else "absent"]==1
    rec["move"]["exact"]["sums"][1]="5/12"
    with pytest.raises(ValueError,match="numerators"):
        estimate(cells,rec,counts)


def test_lost_sign():
    rows=[("AFLT",DAY,3,i,0.,0.,Fraction(),(),0.,0.,Fraction()) for i in range(2)]
    cells={("AFLT",3):[[(Fraction(),)*6],[(Fraction(),)*6]]}
    for metric in ("net","move"):
        result=summary(rows,"author")
        result[metric]["original"]["sign"]=None
        with pytest.raises(ValueError,match="arithmetic"):
            estimate(cells,result,{"net":Counter(),"move":Counter()})


def test_clock_column_is_not_the_pandas_indexer():
    import pandas as pd
    from pair_audit_s607 import check_rights,NAMES,STEP
    data=dict(source_id=range(31042),den=DAY,at=DAY+75*STEP,REF=False,state="FLAT",
              C14=100.,H1=100.,H2=100.,straddle2=False,p2=0)
    for name in NAMES[1:]:
        data["free_"+name]=True
        for prefix in ("","select_","fill_","clean_"):
            data[prefix+name]=False
    frame=pd.DataFrame(data)
    check_rights(frame,"cash_01")
    frame.loc[10,"at"]+=STEP
    with pytest.raises(ValueError,match="domain"):
        check_rights(frame,"cash_01")
