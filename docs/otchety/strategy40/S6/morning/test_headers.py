"""Use invented columns only. No published files, trading calls or estimate."""
import pytest
from forecast_s606_02 import resolve_one,EXTRA


def header(fields,rows=0):
    return dict(rows=rows,sha=("a" if rows else "b")*64,fields=[(n,t,True) for n,t in fields])


@pytest.mark.parametrize("role",["author","independent"])
@pytest.mark.parametrize("table",["orders","events","decisions","trades","ledger","best5_ranking","best5_selected"])
def test_by_name(role,table):
    demand=header([("ticker","null"),("bar","double")])
    proof=header([("bar","int64"),("ticker","string")]+[(x,"bool") for x in EXTRA.get(table,())],1)
    before=repr(demand)
    fields,links=resolve_one(("REF","primary",table),demand,proof,role)
    assert repr(demand)==before and fields==[("ticker","string",True),("bar","int64",True)]
    assert len(links)==2 and all(r["source_sha"]==proof["sha"] and r["sha"]==demand["sha"] for r in links)
    for add in ("ticker","source","new"):
        x=header([("bar","int64"),(add,"string")],1)
        if add!="ticker" or table in EXTRA:
            with pytest.raises(ValueError):
                resolve_one(("REF","primary",table),demand,x,role)


@pytest.mark.parametrize("role",["author","independent"])
@pytest.mark.parametrize("t",["ledger","trades","best5_selected","best5_ranking"])
def test_ctrl(role,t):
    tag=("CTRL","normalized_cut_fullraw",t)
    a=header([("ticker","null"),("vhod","double")])
    b=header([("ticker","string"),("vhod","timestamp[ns]")],4)
    assert resolve_one(tag,a,b,role)[0]==b["fields"]
    for x,y in [(a,dict(b,fields=b["fields"][::-1])),(dict(a,rows=1),b),
                (dict(a,sha=b["sha"]),b),(a,dict(b,rows=0)),(a,dict(a,rows=1,sha="f"*64)),
                (header([("ticker","bool"),("vhod","double")]),b)]:
        with pytest.raises(ValueError):
            resolve_one(tag,x,y,role)


@pytest.mark.parametrize("role",["author","independent"])
def test_always_empty(role):
    key=("CTRL","normalized_cut_standard","events")
    a=header([("ticker","null")])
    assert resolve_one(key,a,a,role)==(a["fields"],[])
    for b in (dict(a,rows=1),header([("ticker","string")]),header([("source","null")])):
        with pytest.raises(ValueError):
            resolve_one(key,a,b,role)
