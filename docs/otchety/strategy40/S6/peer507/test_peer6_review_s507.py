"""Non-market acceptance criteria for the two release modes."""
from copy import deepcopy
import pytest
import peer6_review_s507 as m
from test_peer6_stage_s507 import example,full


def fictitious():
    data=example()
    for r in data["ticker_year"]:
        r["year"]=str(r["year"])
    for r in data["stage"]:
        name,part=r["book"],r["part"]
        x=("E_" if name.startswith("E_") else "")+m.MAIN[name[-1]]
        r.update(control=x,net=0.,x=0.,k=0.,clean=0.,gross=0.,day=None,day_fills=0,
                 primary=None,evening=None,decision="INSUFFICIENT",combined_status="INSUFFICIENT",
                 underpowered=",".join(m.cases(data,name,part)),unstable="",rejected="")
    for r in data["adjustment"]:
        r.update(binary=19,N=m.COUNT,search=1.)
    for r in data["maxT"]:
        r.update(attempts=m.COUNT,guard=1.)
    for r in data["scores"]:
        r.update(measure=0.,w5=0.,exposure=0.)
    return data


@pytest.fixture(scope="module")
def fresh():
    return fictitious()


def test_complete(fresh):
    import codec_s507
    result=m.review(fresh)
    assert len(result["masks"])==6 and len(result["sizes"])==21 and len(result["comparisons"])==75
    assert len(result["contrasts"]["signs"])==80 and len(result["stages"])==12
    assert result["contrasts"]["counts"]["exclusions"]==dict(INSUFFICIENT=1640)
    assert len(codec_s507.packed(result))<64*1024 and all(type(x["year"]) is str for x in fresh["ticker_year"])


@pytest.mark.parametrize("k,v",[("book","Q"),("masks",127),("observed",.1),("holm",.9),("n",127),
                                ("nmax",127),("N",21030),("search",.9),("N",21082.),("binary",18),
                                ("raw",0),("maxT",.99),("attempts",0),("guard",False)])
def test_adjustment(fresh,k,v):
    tab="maxT" if k in ("attempts","guard") else "adjustment"
    data=dict(fresh)
    data[tab]=deepcopy(fresh[tab])
    data[tab][0][k]=v
    with pytest.raises(ValueError):
        m.adjustments(data,{a:dict.fromkeys(range(2015,2022),0.) for a in m.MAIN},dict(R1=4,R2=3))


@pytest.mark.parametrize("k,v",[("primary",False),("day",False),("day_fills",1),("control","A2"),
                                ("rejected","Q"),("unstable","A_N"),("underpowered",""),("x",.01),
                                ("evening",True),("k",1),("net",.01),("decision","REJECT")])
def test_fields(fresh,k,v):
    row=fresh["stage"][0]
    clock=m.index(fresh["clock"],("book","part"))
    changes=m.index(fresh["differences"],("a","b","part"))
    with pytest.raises(ValueError):
        m.stage_outcome(dict(row,**{k:v}),m.cases(fresh,row["book"],row["part"]),clock,changes)


@pytest.mark.parametrize("status",m.OUTCOMES)
@pytest.mark.parametrize("combined",[True,False])
def test_outcome(status,combined):
    clock,money=full()
    p="E_A" if combined else "A"
    b="E_AJ" if combined else "AJ"
    part="R1"
    clock["A",part].update(net=.01,x=1.)
    snap=dict(money[p,b,part],gross=.06)
    money[p,b,part]=snap
    v=dict(book=p,control=b,part=part,eligible=1,year_eligible=0,no_fills="",failed="",net=.05,
           x=.01,k=0.,clean=.02,gross=.06,primary=True,evening=True if combined else None,day_fills=1,
           day=True,underpowered="",unstable="",rejected="",money=True,decision=status)
    x=dict(status="SUPPORTED",weight=1,agreement=True,sign=1)
    if status=="REJECT":
        v["rejected"]="A_J"
        x["sign"]=0
    if status=="INSUFFICIENT":
        v["underpowered"]="A_J"
        x.update(status="INSUFFICIENT",weight=0,agreement=None,sign=None)
    if status=="UNSTABLE":
        x.update(agreement=False)
        v["unstable"]="A_J"
    assert m.stage_outcome(v,{"A_J":x},clock,money)[2]==status
    clock["A",part]["net"]=0
    assert m.stage_outcome(dict(v,day=False,decision="REJECT"),{"A_J":x},clock,money)[2]=="REJECT"


def test_whole_center(fresh):
    data=dict(fresh)
    data["stage"]=deepcopy(data["stage"])
    data["stage"][-1]["combined_status"]="POSITIVE"
    clock=m.index(data["clock"],("book","part"))
    changes=m.index(data["differences"],("a","b","part"))
    with pytest.raises(ValueError,match="joint status"):
        m.verdicts(data,changes,clock)


def components():
    clock={(p,t):dict(n=0,entry_net=0.,k=0.,entry_out=0.) for p,t in m.product(m.BOOKS,m.PARTS)}
    changes={(p,"E_REF",t):dict(net=0.,k=0.,entry_net=0.) for p,t in
             m.product(("E_A","E_B","E_C"),m.PARTS)}
    example=dict(book="E_A",part="R2",kind="DAY",sale="prompt",n=1,gross=.04,
                 net=.03,fee=.01,removed=.03,k=0.)
    clock["E_A","R2"].update(n=1,entry_net=.03,entry_out=.03)
    changes["E_A","E_REF","R2"].update(entry_net=.03,net=.029)
    return [example],clock,changes


def test_carry():
    result=m.split(*components())
    assert len(result)==6 and result[1][-1]==pytest.approx(-.001)


@pytest.mark.parametrize("key,bad",[("n",0),("gross",0.),("fee",0.),("net",0.),("removed",0.),
                                     ("kind","invalid"),("book","REF118"),("k",1.)])
def test_move_component(key,bad):
    rows,clock,changes=components()
    rows[0][key]=bad
    with pytest.raises(ValueError):
        m.split(rows,clock,changes)
