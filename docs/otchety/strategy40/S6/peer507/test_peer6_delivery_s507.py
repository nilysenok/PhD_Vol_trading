"""Only in-memory payloads. The fixed release is never opened in tests."""
import pytest
import peer6_delivery_s507 as d
from codec_s507 import compress


def record(n,extra=False):
    x=dict(group="y",label="2018",n=n,sum_net=.003 if n else 0)
    if n:
        x.update(dates=1,papers=1,winners=1,overnight=0)
        for k in d.METRICS:
            x[k+"_n"]=n if extra or k not in ("evening","first") else 0
            if x[k+"_n"]:
                for i,key in enumerate(d.quantiles(k)):
                    x[key]=i
    return dict(x,book="Q")


def source(items,rename=None):
    if rename is None:
        rename=[]
        for name in dict.fromkeys(r["book"] for r in items):
            for r in items:
                if r["book"]==name:
                    rename.extend(k for k in r if k not in rename and k!="book")
            if "book" not in rename:
                rename.append("book")
    header=d.packed(dict(columns=rename,rows=len(items)))
    body=d.packed([[r.get(k) for k in rename] for r in items])
    raw=header+body
    blob=compress(raw)
    spec=dict(sha=d.sha(blob),bytes=len(blob),plain_bytes=len(raw),plain_sha=d.sha(raw),rows=len(items))
    seen=dict(positive={"trades":list(record(3,True))})
    return blob,spec,seen


@pytest.mark.parametrize("ns",[(0,1,2),(1,0,2),(2,0,1),(0,),(1,),(2,)])
def test_valid(ns):
    items=[record(n,n==2) for n in ns]
    out=d.trades(*source(items))
    assert len(out)==len(ns) and [r["n"] for r in out]==list(ns)


@pytest.mark.parametrize("field,bad",[("sum_net",1),("book","??"),("dates",0),("hi_p50",1),("first_n",0)])
def test_zero(field,bad):
    other=record(0)
    other[field]=bad
    with pytest.raises(ValueError):
        d.trades(*source([record(1,True),other]))


@pytest.mark.parametrize("field,bad",[("net_n",0),("bars_n",2),("net_p99",-1),("evening_p5",1),
                                      ("n",True),("n",1.0),("first_n",-1),("lo_n",0)])
def test_trade_shape(field,bad):
    row=record(1)
    row[field]=bad
    with pytest.raises(ValueError):
        d.trades(*source([record(1,True),row]))


def test_reordered():
    row=record(2,True)
    with pytest.raises(ValueError,match="first appearance"):
        d.trades(*source([row],list(row)[::-1]))


def publication(mp):
    code={k:{"method":"fake"} for k in "modules report study witness publications analyses".split()}
    mp.setitem(d.SCOPE,"method",d.sha(d.packed(code)))
    first=dict(event="START",scope=dict(d.SCOPE),utc="t",calls=0,code=code)
    refs={k:dict(sha="a"*64,plain_sha="b"*64,rows=1,bytes=10,plain_bytes=40) for k in d.COLUMNS}
    refs["trades"]=dict(d.TRADES)
    mp.setattr(d,"SIZE",tuple(sum(v[k] for v in refs.values()) for k in ("rows","plain_bytes","bytes")))
    return first,dict(event="SUCCESS",files=refs,utc="t",calls=0)


def test_receipt(monkeypatch):
    first,last=publication(monkeypatch)
    raw=d.packed(first)+d.packed(last)
    with pytest.raises(ValueError):
        d.journal(raw)
    monkeypatch.setattr(d,"HASH",d.sha(raw))
    assert d.journal(raw)==last["files"]
    with pytest.raises(ValueError):
        d.journal(raw+b"\n")


@pytest.mark.parametrize("field",list(d.SCOPE))
def test_release_mutation(monkeypatch,field):
    first,last=publication(monkeypatch)
    first["scope"][field]=None
    with pytest.raises(ValueError):
        d.metadata(first,last)


@pytest.mark.parametrize("field",list(d.TRADES))
def test_metadata(monkeypatch,field):
    first,last=publication(monkeypatch)
    last["files"]["trades"][field]=0
    with pytest.raises(ValueError):
        d.metadata(first,last)


@pytest.mark.parametrize("option",["rows","files","bytes","plain_bytes","sha","plain_sha","calls","method"])
def test_digest(monkeypatch,option):
    first,last=publication(monkeypatch)
    if option=="files":
        last["files"]["unknown"]={}
    elif option=="calls":
        first["calls"]=False
    elif option=="method":
        first["code"]["modules"]={}
    else:
        last["files"]["support"][option]=0
    with pytest.raises((TypeError,ValueError)):
        d.metadata(first,last)


def test_late_columns_in_one_book():
    rows=[record(1),record(2,True)]
    result=d.trades(*source(rows))
    assert list(result[0])[-1]=="book" and result[0]["first_p95"] is None
    premature=list(dict.fromkeys(k for r in rows for k in r))
    with pytest.raises(ValueError,match="first appearance"):
        d.trades(*source(rows,premature))


def test_late_columns_in_second_book():
    items=[record(1),dict(record(2,True),book="A")]
    result=d.trades(*source(items))
    cols=list(result[0])
    assert cols.index("book")<cols.index("first_p95")
    with pytest.raises(ValueError,match="first appearance"):
        d.trades(*source(items,[k for k in cols if k!="book"]+["book"]))
