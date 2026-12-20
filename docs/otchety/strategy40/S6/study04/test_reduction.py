"""Small independent invariants. No data directory, grant, or trading function."""
import pandas as pd
import pytest
import measure_s604 as project
from direct_s604 import exact,verify_drop
from overlap_s604 import simultaneous
from effects_s604 import COLUMNS
from process_s604 import matched_prices
from sessions_s604 import difference
from flows_s604 import COLUMNS as FLOW, TIMES
from fractions import Fraction


def test_overlap_boundaries_and_last_book():
    events=pd.DataFrame([[0,"2016-01-01T10:00","2016-01-01T10:30"],
                         [12,"2016-01-01T10:30","2016-01-02T00:00"],
                         [18,"2016-01-01T10:20",None],
                         [15,"2016-01-02T12:00",None]],columns=["i","entry","exit"])
    days=["2016-01-01","2016-01-02"]
    assert simultaneous(events,days)==[(0,18,days[0],1),(12,18,days[0],1),(15,18,days[1],1)]


def test_zero_undefined():
    assert exact([])["net"] is None
    d=pd.Timestamp("2016-01-05")
    assert exact([("T",d,True,0.0)])["sign"]==0
    assert exact([("T",d,False,1.)])["sign"] is None
    assert exact([("T",d,True,1.,2**-65,-1.)])["sign"]==1


def test_empty_motion():
    f=pd.DataFrame(columns=["source_id","a_before","b_before","k","first_w","f1"])
    e=pd.DataFrame(columns=COLUMNS)
    F=pd.DataFrame(columns=FLOW+["path"])
    for k in TIMES:
        F[k]=pd.to_datetime(F[k])
    assert not any(len(t) for t in matched_prices(f,e,F).values())


def test_changes():
    a=pd.DataFrame(dict(entry=["14:10","14:10","14:10",None,None],exit=[None,"15:30","17:30",None,None],
                        allowed=[True]*5))
    b=a.copy()
    b.loc[1,"exit"]="17:30"
    b.loc[2,"entry"]="18:20"
    b.loc[3,"entry"]="18:20"
    assert list(difference(a,b))==["same","changed_exit","changed_entry","only_b","unfilled"]


def test_projection():
    inventory={k:k for k in project.EXTRA}
    for path in project.PATHS:
        keys=[*project.BOOK]+(["campaigns"] if path!="REF" else [])+(["prefix"] if path=="Q" else [])
        for k in keys:
            name="selected/id_"+("S6-04:"+path).encode().hex()+"_x/primary/"+k+".parquet"
            inventory[name]="hash"
    assert len(project.select({**inventory,"unknown":"hash"}))==len(inventory)==216
    with pytest.raises(ValueError):
        project.select({k:v for k,v in inventory.items() if not k.endswith("campaigns.parquet")})
