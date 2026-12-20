"""Generate all bytes in memory, including fractional lexemes beyond binary64 resolution."""
from decimal import Decimal
import pytest
import peer6_tokens_s507 as d
import peer6_diagnostic_s507 as entry
from test_exact_s507 import summary,fixture


@pytest.mark.parametrize("s",["-1","1.0","-1.000e0","-0.0","0e-600","10e-1"])
def test_number(s):
    assert d.numeric(Decimal(s))==int(Decimal(s))


@pytest.mark.parametrize("s",["1.0000000000000000001","0.99999999999999999999999999",
                              "1e-700","-1.000000000000000001","true","false","null",'"1"',
                              "2","-2","NaN","Infinity","-Infinity"])
def test_exact_token(s):
    body=("[]\n[["+s+",1,1]]\n").encode()
    with pytest.raises(ValueError):
        d.numeric(d.scan(body,d.SIGNS)[0][0])


def set_tokens(rows):
    fields=list(rows[0])
    payload=d.codec.packed(dict(columns=fields,rows=len(rows)))+d.codec.packed([[r[k] for k in fields] for r in rows])
    return fields,payload,d.scan(payload,fields)


def test_integral_floats():
    a=summary(fixture())
    b=summary(fixture(5,-1))
    first=dict(a,sign=1.,fresh=1.,exact=1.)
    second=dict(b,exact=-1.)
    records=[first,second,summary([])]
    fields,raw,marks=set_tokens(records)
    out,kinds=d.signs(d.codec.rows(raw,fields),marks)
    assert kinds=={"Decimal":4,"int":2,"NoneType":3}
    assert out==[a,b,summary([])] and type(out[0]["sign"]) is int and type(first["sign"]) is float
    for key in set(first)-set(d.SIGNS):
        assert out[0][key]==first[key] and type(out[0][key]) is type(first[key])


@pytest.mark.parametrize("value",[None,0,False,-1.])
@pytest.mark.parametrize("field",d.SIGNS)
def test_substitution(value,field):
    items=[dict(summary(fixture()),**{field:value})]
    with pytest.raises(ValueError):
        d.signs(items,set_tokens(items)[2])


@pytest.mark.parametrize("field",d.SIGNS)
def test_empty(field):
    items=[dict(summary([]),**{field:0.})]
    with pytest.raises(ValueError):
        d.signs(items,set_tokens(items)[2])


def margin(n):
    x=dict(n=n,nominal=n*float(d.WEIGHT),net=.001,gross=.002,fee=.001,rf=.00025,x=.00075)
    for k in "gross fee net rf x".split():
        x["unit_"+k]=x[k]/x["nominal"] if n else None
    return x


def test_margin():
    assert d.margins([margin(2),margin(0)])==dict(defined=1,missing=1,fields=5,scale_bp=10000)


@pytest.mark.parametrize("n",[0,2])
@pytest.mark.parametrize("field","gross fee net rf x".split())
def test_scale(n,field):
    r=margin(n)
    r["unit_"+field]=r["unit_"+field]*10000 if n else 0
    with pytest.raises(ValueError):
        d.margins([r])


def test_scope(monkeypatch):
    known={"support","complete","exclusions","margins"}
    visits=[]
    def checked(p,limit,pin):
        if pin==entry.STOP:
            return b"ok"
        visits.append(p.name[:-9])
        assert p.name.endswith(".jsonl.gz") and visits[-1] in known
        return b"x"
    monkeypatch.setattr(entry.files,"checked",checked)
    monkeypatch.setattr(entry.base,"check_blob",lambda *a:None)
    monkeypatch.setattr(entry.base.delivery,"journal",lambda *_:{k:dict(bytes=1,sha="fake") for k in known|{"other"}})
    monkeypatch.setattr(entry,"inflate",lambda *a:b"")
    monkeypatch.setattr(entry.tokens,"inspect",lambda *a:([{}],{}))
    events=[]
    entry.examine(lambda event,**kwargs:events.append(event))
    assert set(visits)==known and events==["SEALED"]+4*["PROVED"]
