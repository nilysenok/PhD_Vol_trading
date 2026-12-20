"""Only fabricated lifecycles and hashes, including silent errors in the last fixture."""
import pytest
import verify_samples as check

FAKE={str(i):"5"*64 for i in range(77)}


def stream():
    yield dict(event="START",waves=check.WAVES,calls=0,code=FAKE)
    for label in check.LABELS:
        yield dict(event="FIXTURE",label=label)
        for role in check.ROLES:
            yield dict(event="ROLE",role=role,signatures=283,calls=0,keys="e"*64,scope=label,decision="SYNTHETIC")
            yield dict(event="BOUND",role=role,count=283,calls=0)
            for name in check.PATHS:
                yield dict(event="BEGIN",name=name)
                yield dict(event="DONE",name=name)
            yield dict(event="SEALED",role=role,calls=0,files=dict.fromkeys(check.KEYS,"1"*64),used=2**21)
        n={**check.SIZES,"W":1032,"I":31042,"F":37*31042}
        yield dict(event="MATCH",calls=0,signs=check.expected(label),seconds=3.,
                   summary={k:dict(sha="a"*64,rows=n.get(k,0),bytes=120000) for k in check.ALL},
                   details={k:dict(max_abs=0.,rows=n.get(k,0)) for k in check.KEYS})
    yield dict(event="PASS",calls=0,parquet=dict.fromkeys(check.ROLES,3*2**21),csv=3*(262144+51*(120000+4096)))


def test_ok():
    assert len(check.sequence(stream(),FAKE))==3


@pytest.mark.parametrize("event,key,value",[
    ("START","calls",1),("FIXTURE","label","bad"),("ROLE","signatures",182),
    ("BOUND","role","miss"),("BEGIN","name","bad"),("DONE","name","other"),
    ("SEALED","used",-1),("SEALED","files",{}),("MATCH","calls",1),
    ("MATCH","seconds",float("inf")),("MATCH","signs",{}),("PASS","csv",123)])
def test_mutations(event,key,value):
    items=list(stream())
    next(row for row in reversed(items) if row["event"]==event)[key]=value
    with pytest.raises(ValueError):
        check.sequence(items,FAKE)


@pytest.mark.parametrize("name,key,value",[
    ("price","rows",0),("entry_bridge","sha","5"*63),("joint","bytes",2**30),("effects","rows",1598),
    ("clock","bytes",True),("P","rows",8101),("state","sha","G"*64)])
def test_catalogue(name,key,value):
    items=list(stream())
    items[-2]["summary"][name][key]=value
    with pytest.raises(ValueError):
        check.sequence(items,FAKE)


@pytest.mark.parametrize("name,key,value",[
    ("P","rows",8099),("F","max_abs",1.e-16),("W","rows",516),("I","rows",31043),
    ("O","max_abs",1.e-11),("D","max_abs",float("nan")),("G","rows",-1)])
def test_reports(name,key,value):
    items=list(stream())
    items[-2]["details"][name][key]=value
    with pytest.raises(ValueError):
        check.sequence(items,FAKE)


def test_summary_catalogue(monkeypatch):
    from test_aggregate_s607 import test_no_trades as fabricated
    import summary_s607
    original=summary_s607.summarize

    def census(*args):
        tables=original(*args)
        assert tables.keys()==check.ALL
        # The invented calendar uses one instrument for rights and 17 for finance.
        for key,want in check.SIZES.items():
            if key not in {"O","S","C","V","scores"}:
                assert len(tables[key])==want,key
        return tables

    monkeypatch.setattr(summary_s607,"summarize",census)
    fabricated(monkeypatch)
