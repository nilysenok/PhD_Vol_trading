"""Reproduce the mixed-type scope with fictitious compressed blocks only."""
from copy import deepcopy
import pytest
import peer6_result02_s507 as d
from codec_s507 import compress,sha,packed
from test_peer6_tokens_s507 import margin
from test_exact_s507 import fixture,summary
from test_peer6_delivery_s507 import record
from test_peer6_result_s507 import Protected


def seal(rows):
    fields=list(rows[0])
    raw=packed(dict(rows=len(rows),columns=fields))+packed([[r[k] for k in fields] for r in rows])
    z=compress(raw)
    return z,fields,dict(sha=sha(z),bytes=len(z),plain_sha=sha(raw),plain_bytes=len(raw),rows=len(rows))


def example(mp):
    keys={}
    blobs={}
    pins={}
    proof={}
    for k in d.COLUMNS:
        if k=="margins":
            rows=[margin(0),margin(1)]
            proof[k]=dict(rows=2,detail=dict(defined=1,missing=1,fields=5,scale_bp=10000))
        elif k in d.tokens.FIELDS:
            rows=[dict(summary(fixture()),sign=1.,fresh=1.,exact=1.),summary([])]
            proof[k]=dict(rows=2,detail=dict(Decimal=3,NoneType=3))
        elif k=="trades":
            rows=[record(1,True)]
        else:
            rows=[dict(n=2,gross=.01)]
        blobs[k],keys[k],pins[k]=seal(rows)
        if k in d.tokens.FIELDS:
            mp.setitem(d.tokens.FIELDS,k,sha(" ".join(keys[k]).encode()))
    return pins,blobs,dict(matrix=keys,positive=keys),proof


def test_strict_all(monkeypatch):
    z=d.decode(*example(monkeypatch))
    assert len(z)==44 and type(z["complete"][0]["sign"]) is int
    assert type(z["complete"][0]["contrast"]) is float
    assert z["complete"][1]["sign"] is None and type(z["scores"][0]["gross"]) is float
    assert type(z["exclusions"][0]["agreement"]) is bool


@pytest.mark.parametrize("item",["missing","type","rows","plain_sha","sha","columns","trailing"])
def test_failed_digest(monkeypatch,item):
    pins,data,keys,proof=example(monkeypatch)
    k="support"
    if item=="missing":
        del data[k]
    if item=="type":
        proof[k]["detail"]={"int":3,"NoneType":3}
    if item=="rows":
        proof[k]["rows"]=1
    if item in ("plain_sha","sha"):
        pins[k][item]="e"*64
    if item=="columns":
        keys["matrix"][k].reverse()
    if item=="trailing":
        data[k]+=b"X"
        pins[k].update(sha=sha(data[k]),bytes=len(data[k]))
    with pytest.raises(ValueError):
        d.decode(pins,data,keys,proof)


def signed(mp):
    refs,_,_,proof=example(mp)
    code=dict(fake="X")
    mp.setattr(d,"PRIOR",sha(packed(code)))
    rows=[dict(event="START",manifest=d.base.delivery.HASH,prior=d.diag.STOP,scope=d.tokens.FIELDS,code=code),
          dict(event="SEALED",files={k:refs[k] for k in d.tokens.FIELDS}),
          *[dict(event="PROVED",table=k,**v) for k,v in proof.items()],dict(event="SUCCESS")]
    return refs,[dict(r,calls=0) for r in rows]


@pytest.mark.parametrize("mutate",["ok","event","calls","scope","table","code","seal","prior","pin"])
def test_control(monkeypatch,mutate):
    refs,rows=signed(monkeypatch)
    if mutate in ("scope","code","prior"):
        rows[0][mutate]=None
    if mutate in ("event","calls","table"):
        rows[2][mutate]="skip"
    if mutate=="seal":
        rows[1]["files"]={}
    raw=b"".join(map(packed,rows))
    if mutate!="pin":
        monkeypatch.setattr(d,"DIAG",sha(raw))
    if mutate=="ok":
        assert set(d.previous(raw,refs))==set(d.tokens.FIELDS)
    else:
        with pytest.raises(ValueError):
            d.previous(raw,refs)


def test_separate_terminal(monkeypatch):
    events=[]
    monkeypatch.setattr(d,"RECEIPT",Protected())
    monkeypatch.setattr(d.files,"log",lambda f,event,**kwargs:events.append(event))
    monkeypatch.setattr(d,"code",lambda:{})
    monkeypatch.setattr(d.base,"space",lambda:None)
    def denied(emit):
        assert events==["START"]
        raise ValueError("blocked")
    monkeypatch.setattr(d,"read",denied)
    with pytest.raises(ValueError,match="blocked"):
        d.run()
    assert events==["START","STOP"]
    with pytest.raises(FileExistsError):
        d.run()
