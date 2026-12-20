"""Small analytic exercises. No strategy callback or historical data."""
from pathlib import Path
import pandas as pd
import pytest
from fixture_s605 import DAY,DATES,WHEN,block,make_days,MODES,SYMBOLS
from source_s605 import paper,QUOTES,ARM
from screen_s605 import PAIRS,EXTRA,support,matched_support
from matched_s605 import match,MATCHES


def test_catalogue():
    for kind in MODES:
        dates=make_days(kind)
        assert sorted(set(dates))==dates and dates[-1].year==2021 and min(dates).year==2014
    assert len(ARM)==19 and len(PAIRS)==19 and len(EXTRA)==9
    assert len(set(ARM))==19 and len(set(PAIRS+EXTRA))==28


def test_oracle_values():
    raw=pd.DataFrame(block(DAY,0,"oracle"),columns=["vremya",*QUOTES])
    for role in ("author","independent"):
        val,_=next(paper("AFLT",raw,pd.DatetimeIndex([DAY]),role))
        assert all(val[k] for k in ARM[2:])
        assert (val["first_A_minute"],val["first_B_minute"],val["first_C_minute"])==(1020,1020,990)


@pytest.fixture(scope="module")
def rights():
    day=DATES[0]
    rows=[]
    for i in range(17):
        raw=pd.DataFrame(block(day,i,"matrix"),columns=["vremya",*QUOTES])
        ar,br=(next(paper(SYMBOLS[i],raw,pd.DatetimeIndex([day]),role)) for role in ("author","independent"))
        assert ar==br
        rows.append(ar[0])
    records=[]
    ranks=[]
    for j in (0,1,2,3):
        for i,s in enumerate(SYMBOLS):
            r=dict(rows[i],den=day+pd.Timedelta(days=365*j),ticker=s,REF=False)
            for k in ARM[1:]:
                r["fill_"+k]=r["select_"+k]=r[k]
                if r[k]:
                    ranks.append(dict(path=k,part="R1",ticker=s,vhod=r["den"]+pd.Timedelta(hours=18),
                                      value=(10-i)*.00001))
            records.append(r)
    return pd.DataFrame(records),pd.DataFrame(ranks)


def test_diagnostics(rights):
    frame,ranks=rights
    frame=frame.copy()
    # Occupied centers keep their original qualification on purchases of the control.
    for k in ("A","B","C"):
        frame["select_"+k]=frame["fill_"+k]=False
    a,b=(match(frame,ranks,role) for role in ("author","independent"))
    assert a==b
    assert all(v["all"]["D"] is None for k,v in a.items() if k.endswith("R2"))
    assert len(list(matched_support(a)))==28 and len(a)==14
    assert sum(len(v)-1 for k,v in a.items() if not k.startswith("CG_"))==246
    assert sum(len(v)-1 for k,v in a.items() if k.startswith("CG_"))==41


def test_diagnostic_error(rights):
    frame,ranks=rights
    frame=frame.copy()
    frame.loc[frame.AJ,"h_A"]="0"
    for role in ("author","independent"):
        with pytest.raises(ValueError):
            match(frame,ranks,role)
