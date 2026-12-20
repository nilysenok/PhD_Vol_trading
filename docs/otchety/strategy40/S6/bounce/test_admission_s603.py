"""Approval and reader boundary checks on generated values. No historical input."""
import pytest
import json
from admission_s603 import counts,request,approval,pair_request,packed,REL
from execute_s603 import recover,generated
from types import SimpleNamespace
from session_s603 import account,provenance

BASE=counts(b"S5=9539 S6=11133 N=20672")
ZERO,ONE,TWO="0"*64,"1"*64,"2"*64


def author():
    return request("author","01",ZERO,ONE,BASE)


@pytest.mark.parametrize("key,value",[("calls",12.),("limit",1),("calls",True),("role","independent"),
        ("out","../x"),("cutoff","2018-01-01"),("round","S6-01:v2"),("attempt","03"),
        ("author_run_sha256",ZERO),("proof_sha256",ONE),("release_sha256",ZERO),("extra",1),
        ("before",dict(BASE,N=20672.)),("before",dict(BASE,S6=11145))])
def test_bad_grant(key,value):
    raw=packed(dict(author(),**{key:value}))
    with pytest.raises(ValueError):
        approval(raw,author())


def test_auth():
    spec=author()
    assert spec["out"]==REL+"S603_author_01" and spec["before"]==BASE
    assert len(approval(packed(spec),spec))==64
    bad=b'{"calls":12,'+packed(spec)[1:]
    with pytest.raises(ValueError):
        approval(bad,spec)
    with pytest.raises(ValueError):
        request("independent","01",ZERO,ONE,BASE)
    second=request("independent","01",ZERO,ONE,BASE,TWO)
    assert second["before"]==dict(S5=9539,S6=11145,N=20684)
    pair=pair_request("01",ZERO,ONE,BASE,dict(author=ZERO,independent=TWO))
    assert pair["calls"]==0 and pair["before"]==dict(S5=9539,S6=11157,N=20696)
    with pytest.raises(ValueError):
        pair_request("01",ZERO,ONE,BASE,dict(author=ZERO,independent=ZERO))


@pytest.mark.parametrize("raw",[b"",b"S5=9500 S6=11133 N=20609",b"S5=9539 S6=11133 N=20553",b"S5=9462 S6=11133 N=20553",
        b"S5=9464 S6=11090 N=20672",b"S5=9539 S6=11133 N=20672\n"*2])
def test_counter(raw):
    with pytest.raises(ValueError):
        counts(raw)


@pytest.mark.parametrize("value",["R","history","../","oracle","edge"])
def test_foreign_fixture(value):
    with pytest.raises(ValueError):
        generated(value)


def test_scope():
    grant=dict(synthetic=True,role="author")
    for kind in ("R","fake"):
        with pytest.raises(ValueError):
            provenance(kind,"author",grant)
    session=SimpleNamespace(kind="R",role="author",closed=False,starts=[],meta={"authority":grant})
    with pytest.raises(ValueError):
        recover(session,"R","author",grant)
    with pytest.raises(ValueError):
        recover(session,"positive","author",grant)


def test_account():
    row=dict(name="S6-03:CTRL",attempt_id="a",run_id="b",provenance_sha256=ONE,inputs=ZERO)
    assert b"synthetic" not in account([row],"R")
    assert b"START; S6-03:v1 R" in account([row],"R")
    assert account([row],"cash")!=account([row],"R")


@pytest.mark.parametrize("interrupt",[False,True])
def test_failure_prefix(interrupt):
    import tempfile
    from pathlib import Path
    from session_s603 import Ledger,Publication,checked_bytes,parse_entry,TEMP
    from c131_budget import Budget
    root=Path(tempfile.mkdtemp(dir=TEMP,prefix="S603_test_cash_error_"))/"author"
    root.mkdir()
    budget=Ledger(root,"author","cash")
    s=Publication(budget,"author","cash",dict(synthetic=True,role="author"))
    s.bound=budget.write(s.root/"inputs.json",packed(dict(inputs="artificial")))
    actions=[]
    def emit(event,**fields):
        assert checked_bytes(s.registry)==account([fields["start"]],"cash")
        assert checked_bytes(s.logpath).endswith(packed(fields["start"]))
        actions.append(event)
    def enter(policy):
        assert policy=="CTRL" and actions==["CALL"]
        if interrupt:
            budget.stopped=True
            raise KeyboardInterrupt
        raise RuntimeError("artificial")
    with pytest.raises((KeyboardInterrupt,RuntimeError)) as ex:
        s.invoke("CTRL",SimpleNamespace(call=enter),emit)
    s.aborted(ex.value)
    with pytest.raises(ValueError):
        s.invoke("CTRL",SimpleNamespace(call=enter),emit)
    assert actions==["CALL"] and len(s.starts)==1
    rows=list(map(parse_entry,checked_bytes(s.logpath).splitlines()))
    if interrupt:
        terminal=Budget.recover(root)
        assert terminal["status"]=="INTERRUPTED" and terminal["attempt_id"]==s.starts[0]["attempt_id"]
        assert rows[-1]["status"]=="START"
    else:
        assert Budget.recover(root) is None
        assert rows[-2]["status"]=="ERROR" and rows[-1]["status"]=="RUN_ERROR"
        assert len(rows[-1]["not_run"])==11
