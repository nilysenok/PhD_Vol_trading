"""Schema contracts exercised on invented columns only."""
import pytest
from schemas_s607 import project,EXTRA


def record(rows,digest,fields):
    return dict(rows=rows,sha=digest,fields=fields)


def field(name,kind="string"):
    return name,kind,True


@pytest.mark.parametrize("old",["null","double"])
@pytest.mark.parametrize("new",["string","timestamp[ns]","int64","bool"])
@pytest.mark.parametrize("book",["CTRL","REF"])
def test_empty(old,new,book):
    key=book+"/primary/trades"
    blank=record(0,"one",[field("name",old)])
    full=record(1,"two",[field("name",new)])
    fields,edits=project(key,blank,"same-role",full)
    assert fields==full["fields"]
    assert edits==[dict(name="name",old=old,kind=new,key=key,sha="one",source="same-role",source_sha="two")]


@pytest.mark.parametrize("table",["events","orders","decisions","ledger"])
@pytest.mark.parametrize("bad",["none","extra","drops","duplicate","same","null","empty","nonempty","nullable"])
def test_projection(table,bad):
    a=record(0,"a",[field("name","null"),field("id","double")])
    b=record(1,"b",[field("id","int64"),field("name")]+[field(x) for x in EXTRA.get(table,())])
    if bad=="extra":
        b["fields"].append(field("extra"))
    if bad=="drops":
        b["fields"].pop()
    if bad=="duplicate":
        b["fields"].append(field("name"))
    if bad=="same":
        b["sha"]="a"
    if bad=="null":
        b["fields"][0]=field("id","null")
    if bad=="empty":
        b["rows"]=0
    if bad=="nonempty":
        a["rows"]=1
    if bad=="nullable":
        b["fields"][0]=("id","int64",False)
    if bad=="none":
        result,records=project("REF/primary/"+table,a,"synthetic",b)
        assert result==[field("name"),field("id","int64")] and len(records)==2
    else:
        with pytest.raises(ValueError):
            project("REF/primary/"+table,a,"synthetic",b)


@pytest.mark.parametrize("case",["order","defined","events","uncertain","different"])
def test_ctrl(case):
    key="CTRL/view/events" if case in ("events","different","uncertain") else "CTRL/view/ledger"
    a=record(0,"a",[field("a","null"),field("b","null")])
    b=record(0,"b",a["fields"].copy())
    if case=="events":
        assert project(key,a,"earlier",b)==(a["fields"],[])
        return
    if case=="order":
        b.update(rows=1,fields=[field("b"),field("a")])
    if case=="defined":
        a["fields"][0]=field("a","int64")
        b.update(rows=1,fields=[field("a"),field("b")])
    if case=="different":
        b["fields"].reverse()
    if case=="uncertain":
        a["fields"][0]=b["fields"][0]=field("a")
    with pytest.raises(ValueError):
        project(key,a,"earlier",b)
