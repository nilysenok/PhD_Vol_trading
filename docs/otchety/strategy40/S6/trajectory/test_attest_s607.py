"""Clock comparisons ignore only elapsed measurement noise in a fixed workload."""
import pytest
from attest_s607 import same_clock


@pytest.mark.parametrize("k,v",[("bars",False),("kept",41),("paths",23),("decisions",0),("index",-1.),
                                ("sparse",float("nan")),("full",0.),("index",float("inf")),("k",1)])
def test_comparison(k,v):
    row=dict(bars=500,kept=40,paths=24,decisions=119,index=.1,sparse=.23,full=.6)
    same_clock(row,dict(row,index=.2,full=.8,sparse=.22))
    with pytest.raises(ValueError):
        same_clock(row,dict(row,**{k:v}))


@pytest.mark.parametrize("name",["plan","storage","pairs"])
@pytest.mark.parametrize("key",["code","event","calls","no_id"])
def test_witness(name,key):
    from attest_s607 import check_start,CODE,PLAN,PRIOR,LOAD
    script={"plan":"audit_s607_plan.py","storage":"audit_s607_load.py","pairs":"audit_s607.py"}[name]
    row=dict(event="START",calls=0,code=CODE[script] if name=="plan" else {script:CODE[script]})
    if name=="storage":
        row.update(plan=PLAN,forecast=PRIOR,source=LOAD)
    check_start(name,row)
    wrong={"event":"PASS","calls":False,"code":{script:"1"*64} if name!="plan" else "0"*64}
    if key=="no_id":
        row["code"]={script:CODE[script]} if name=="plan" else {"other":CODE[script]}
    else:
        row[key]=wrong[key]
    with pytest.raises(ValueError):
        check_start(name,row)


@pytest.mark.parametrize("key",["plan","forecast","source"])
def test_mixed_receipts(key):
    from attest_s607 import check_start,CODE,PLAN,PRIOR,LOAD
    row=dict(event="START",calls=0,code=CODE,plan=PLAN,forecast=PRIOR,source=LOAD)
    check_start("storage",row)
    row[key]="1"*64
    with pytest.raises(ValueError):
        check_start("storage",row)
