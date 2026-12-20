"""Original source types and the missing, rejecting and positive cases on fictitious rows."""
from itertools import product
import pytest
import peer6_stage_s507 as m
from test_peer6_matrix02_s507 import imagined
from peer6_matrix02_s507 import adapt
from peer6_matrix03_s507 import NEW

ORDER={"A":["AJ","Q","AR","A2"],"B":["BY","Q","BR","B2"],"C":["Q","CR","C2"]}


def full():
    counts={(p,t):{"n":1} for p,t in product(m.a.BOOKS,m.PARTS)}
    money={(l,r,t):dict(net=.05,xs=.01,clean=.02,k=0.) for l,r in m.pairings()[0] for t in m.PARTS}
    return counts,money


@pytest.mark.parametrize("book",["A","B","C","E_A","E_B","E_C"])
@pytest.mark.parametrize("part",["R1","R2"])
def test_decision(book,part):
    clock,money=full()
    calc=lambda:m.evaluate(book,part,clock,money)
    assert calc()==(True,"","")
    raw=ORDER[book[-1]]
    sides=["E_"+k for k in raw]+["E_REF"] if book.startswith("E_") else raw
    for p in sides:
        money[book,p,part]["xs"]=0.
    assert calc()==(False,"",",".join(sides))
    clock[sides[1],part]["n"]=0
    assert calc()==(False,sides[1],",".join(k for k in sides if k!=sides[1]))
    clock[book,part]["n"]=0
    assert calc()==(None,book+","+sides[1],"")


@pytest.mark.parametrize("column",["net","xs","clean","k"])
@pytest.mark.parametrize("v",[-1.e-18,0.,1.e-18])
def test_exact_threshold(column,v):
    counts,values=full()
    values["A","AJ","R2"][column]=v
    ok=v>0 or column=="k" and v==0
    assert m.evaluate("A","R2",counts,values)==(ok,"","" if ok else "AJ")


@pytest.mark.parametrize("source,absent",[("E_REF","E_REF"),("A","E_A"),("E_A","E_A"),
                                          ("Q","E_Q"),("E_Q","E_Q"),("AJ","E_AJ")])
def test_carry_without_entry(source,absent):
    counts,values=full()
    counts[source,"R1"]=dict(n=0,net=.25)
    assert m.evaluate("E_A","R1",counts,values)==(None,absent,"")
    values["E_A","E_AR","R1"]["k"]=-.01
    if absent!="E_A":
        assert m.evaluate("E_A","R1",counts,values)==(False,absent,"E_AR")


def example():
    data=imagined()
    for r in data["stage"]:
        k=r["book"]
        controls=ORDER[k[-1]]
        if k.startswith("E_"):
            controls=["E_"+c for c in controls]+["E_REF"]
        r.update(money=None,failed="",no_fills=",".join([k,*controls]))
    return adapt(data)


def test_all_44_missing():
    assert len(NEW)==4
    result=m.review(example())
    assert len(result["stages"])==12 and all(row[4] is None for row in result["stages"])
    assert result["exchanges"]==246 and result["differences"]==186
    assert len(result["conditional"])==80


@pytest.mark.parametrize("key,bad",[("money",0),("money",False),("money","null"),("money",True),
                                    ("failed","Q"),("no_fills",""),("no_fills","A,Q,AJ,AR,A2"),
                                    ("years","POSITIVE"),("eligible",0)])
def test_wrong_stage(key,bad):
    data=example()
    data["stage"][0][key]=bad
    with pytest.raises(ValueError):
        m.review(data)


@pytest.mark.parametrize("bad",[1,0,"true","false",[],{}])
def test_logical_identity(bad):
    data=example()
    x,y=full()
    for r in data["stage"]:
        r.update(money=True,failed="",no_fills="")
    data["stage"][0]["money"]=bad
    with pytest.raises(ValueError,match="three-valued"):
        m.decisions(data,y,x)
