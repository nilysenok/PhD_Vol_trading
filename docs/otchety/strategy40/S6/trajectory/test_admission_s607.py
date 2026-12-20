"""Approval and reader boundary checks on generated values. No historical input."""
import pytest
import json
from admission_s607 import counts,request,approval,pair_request,packed,REL
from execute_s607 import recover,generated
from types import SimpleNamespace
from session_s607 import account,provenance

from count_s607 import LINK,LINE,release,verify
import count_s607 as counter
ACT=LINE+b"\n"+LINK+b"3"*64+b"\n"
BASE=dict(S5=9795,S6=11287,N=21082)
ZERO,ONE,TWO="0"*64,"1"*64,"2"*64


def author():
    return request("author","01",ZERO,ONE,BASE)


@pytest.mark.parametrize("key,value",[("calls",26.),("limit",1),("calls",True),("role","independent"),
        ("out","../x"),("cutoff","2018-01-01"),("round","S6-01:v2"),("attempt","03"),
        ("author_run_sha256",ZERO),("proof_sha256",ONE),("release_sha256",ZERO),("extra",1),
        ("before",dict(BASE,N=21082.)),("before",dict(BASE,S6=11145))])
def test_bad_grant(key,value):
    raw=packed(dict(author(),**{key:value}))
    with pytest.raises(ValueError):
        approval(raw,author())


def test_auth():
    spec=author()
    assert spec["out"]==REL+"S607_author_01" and spec["before"]==BASE
    assert len(approval(packed(spec),spec))==64
    bad=b'{"calls":26,'+packed(spec)[1:]
    with pytest.raises(ValueError):
        approval(bad,spec)
    with pytest.raises(ValueError):
        request("independent","01",ZERO,ONE,BASE)
    second=request("independent","01",ZERO,ONE,BASE,TWO)
    assert second["before"]==dict(S5=9795,S6=11313,N=21108)
    pair=pair_request("01",ZERO,ONE,BASE,dict(author=ZERO,independent=TWO))
    assert pair["calls"]==0 and pair["before"]==dict(S5=9795,S6=11339,N=21134)
    with pytest.raises(ValueError):
        pair_request("01",ZERO,ONE,BASE,dict(author=ZERO,independent=ZERO))


@pytest.mark.parametrize("raw",[b"",b"S5=9500 S6=11133 N=20609",b"S5=9539 S6=11133 N=20553",b"S5=9462 S6=11133 N=20553",
        b"S5=9464 S6=11090 N=20672",b"S5=9539 S6=11133 N=20672\n"*2])
def test_counter(raw):
    with pytest.raises(ValueError):
        release(raw)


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
    row=dict(name="S6-07:CTRL",attempt_id="a",run_id="b",provenance_sha256=ONE,inputs=ZERO)
    assert b"synthetic" not in account([row],"R")
    assert b"START; S6-07:v1 R" in account([row],"R")
    assert account([row],"cash")!=account([row],"R")


@pytest.mark.parametrize("interrupt",[False,True])
def test_failure_prefix(interrupt):
    import tempfile
    from pathlib import Path
    from session_s607 import Ledger,Publication,checked_bytes,parse_entry,TEMP
    from c131_budget import Budget
    root=Path(tempfile.mkdtemp(dir=TEMP,prefix="S607_test_cash_error_"))/"author"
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
        assert len(rows[-1]["not_run"])==25

@pytest.mark.parametrize("raw",[ACT+LINK,ACT+LINE,ACT.replace(b"9795",b"9692"),ACT.replace(b"11287",b"11261"),
                       ACT.replace(b"21082",b"20887"),ACT.replace(b"507_",b"506_"),ACT[:-2]+b"z",
                       ACT.replace(b"COUNT=",b"count="),ACT+b" COUNT=stale"])
def test_unique(raw):
    with pytest.raises(ValueError):
        release(raw)


def test_quota():
    from session_s607 import CAP,OTHER,LIMIT
    assert author()["limit"]==author()["reserve"]==CAP==3*1024**3
    assert OTHER==3*1024**3 and LIMIT==256*1024**2


def counter_rows(strategy,base,start):
    publications=[]
    for j,role in enumerate(("author","independent")):
        ids=[f"{start+26*j+i:032x}" for i in range(26)]
        publications.append(dict(role=role,strategy=strategy,ids=ids))
    return dict(event="PASS",current=base,N=sum(base.values()),publications=publications)


@pytest.mark.parametrize("case",["valid","dup","cross","link","future","reversed","short","count","prefix",
                                 "not_s5","number","grant","fresh","cancelled"])
def test_future_only_if_linked(monkeypatch,case):
    prev=packed(counter_rows("S6",counter.BASE.copy(),0))
    monkeypatch.setattr(counter,"PREVIOUS",counter.sha(prev))
    event=counter_rows("S5",counter.AFTER.copy(),52)
    event["previous"]=counter.sha(prev)
    x,y=event["publications"]
    if case=="dup":
        x["ids"][-1]=y["ids"][0]
    if case=="cross":
        x["ids"][0]="0"*32
    if case=="link":
        event["previous"]=ZERO
    if case=="future":
        event["current"]["S5"]+=1
    if case=="reversed":
        event["publications"].reverse()
    if case=="short":
        x["ids"].pop()
    if case=="count":
        event["N"]=21082.
    if case=="prefix":
        prev=prev+b" "
    if case=="not_s5":
        y["strategy"]="S6"
    if case=="number":
        x["ids"][0]="z"*32
    if case=="cancelled":
        event["event"]="STOP"
    raw=packed(event)
    act=LINE+b"\n"+LINK+counter.sha(raw).encode()+b"\n"
    if case=="grant":
        act=ACT
    if case=="fresh":
        raw+=b"\n"
    if case=="valid":
        assert verify(prev,raw,act)==BASE
    else:
        with pytest.raises(ValueError):
            verify(prev,raw,act)


@pytest.mark.parametrize("change",["ok","net","move","zero","none","empty","unstable","den","m1","sum","weight","binary","tail"])
def test_two_components(change):
    from execute_s607 import sign_totals
    def outcome():
        sign=None if change in ("none","empty") else 1
        row=dict(sign=sign,stable=None if sign is None else True)
        for k in ("original","fresh","exact"):
            row[k]=(dict(sign=sign,m1=None,m2=None,D=None,sums=["0","0"]) if sign is None else
                    dict(sign=sign,m1=5.,m2=3.,D=2.,sums=["1/2000","3/10000"]))
        return row
    rec=dict(weight=int(change not in ("none","empty")),net=outcome(),move=outcome())
    if change in ("net","move"):
        rec[change]["fresh"]["sign"]=False
    if change=="unstable":
        rec["move"]["fresh"]=dict(sign=-1,m1=3.,m2=5.,D=-2.,sums=["3/10000","1/2000"])
        rec["move"]["stable"]=False
    if change=="empty":
        rec["net"]["exact"]["D"]=0
    if change=="zero":
        rec["net"]["sign"]=0
    if change=="den":
        rec["weight"]=2
    if change=="m1":
        rec["net"]["exact"]["m1"]=5.00000000001
    if change=="sum":
        rec["move"]["fresh"]["sums"][0]="1/10000"
    if change=="weight":
        rec["weight"]=True
    if change=="binary":
        rec["net"]["sign"]=True
    if change=="tail":
        rec["net"]["original"]["D"]=1.99
    args=({"group":{"all":rec}},[rec])
    if change in ("ok","none","unstable"):
        got=sign_totals(*args)
        assert got["move"]["empty"]==int(change=="none")
        assert got["move"]["unstable"]==int(change=="unstable")
    else:
        with pytest.raises(ValueError):
            sign_totals(*args)
