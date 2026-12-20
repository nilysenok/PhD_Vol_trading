"""One whole imaginary set of schema-shaped summaries and mutations with exact coverage."""
from itertools import product
import pytest
import audit_s507 as a
import model_s507 as m
from test_money_s507 import front
from test_exact_s507 import NAMES,summary
from exact_s507 import STAGES,CASH


def empty():
    data={name:[] for name in m.COLUMNS}
    g,books=front()
    data["scores"]=[dict(book=k,trades=0,**v) for k,v in books.items()]
    data["fronts"]=g
    totals=dict.fromkeys("net rf fee gn gi b dv xs u exp buy sell".split(),0.)
    for b in m.BOOKS:
        for t in a.PERIODS:
            n=7 if t=="R" else len(m.PARTS[t])
            data["slices"].append(dict(book=b,group="total" if t=="R" else "part",dates=n,label=t,**totals))
            if t!="R":
                x=dict.fromkeys("net x funding fee entry_net k entry_out reduced financial_out".split(),0.)
                data["clock"].append(dict(book=b,part=t,n=0,**x))
        for y in m.YEARS:
            data["slices"].append(dict(book=b,group="year",label=str(y),dates=1,**totals))
            for name in sorted(NAMES):
                data["ticker_year"].append(dict(book=b,year=y,t=name,**totals))
    for k in m.MAIN:
        for n in (128,16):
            row=dict(book=k,masks=n,observed=0.,n=n,nmax=n,holm=1.)
            data["maxT"].append(dict(**row,attempts=None,guard=None))
            data["adjustment"].append(dict(**row,binary=None,search=None,N=None,raw=1.,maxT=1.))
    for x,y in sorted(m.pairings()[2]):
        for t in a.PERIODS:
            row=dict(totals)
            row.update(a=x,b=y,part=t,gross=0.,entry_net=0.,k=0.,reduced=0.,clean=0.)
            data["differences"].append(row)
            if (x,y) not in m.pairings()[1]:
                continue
            for axis in a.AXES:
                r=dict(a=x,b=y,part=t,axis=axis,delta=0.,gross=0.,saved=0.,ratio=None,
                       frequency=None,quality=None,same_net=None,same_x=None)
                for prefix in ("left_","right_"):
                    side=dict.fromkeys("nominal gross gap body payout fee net rf x strict_net strict_x strict_rf load".split(),0.)
                    r.update({prefix+z:v for z,v in dict(side,n=0).items()})
                data["exchange"].append(r)
    for (book,t),info in m.labels().items():
        base=dict(book=book,part=t,**info)
        core={**summary([]),**base}
        data["support"].append(dict(**core,evidence="d"*64))
        data["complete"].append(dict(core))
        for label in sorted(NAMES|set(map(str,m.PARTS[t]))):
            data["exclusions"].append(dict(**core,excluded=label))
        for k,s in product(STAGES,(0,1)):
            data["shapes"].append(dict(**base,side=s,stage=k,n=0,tickers=0,mass=0,dates=0,net=None,
                                       net_mass=0,**dict.fromkeys(["nominal_"+f for f in CASH])))
    for prefix,k,t in product(("","E_"),m.MAIN,m.PARTS):
        n=len(m.REQUIRED[k].split())
        data["stage"].append(dict(book=prefix+k,part=t,required="INSUFFICIENT",years="INSUFFICIENT",
                               eligible=n,year_eligible=n*len(m.PARTS[t]),sufficient=0,year_sufficient=0,money=False))
    return data


@pytest.fixture(scope="module")
def template():
    return empty()


def test_basket(template):
    proof=a.verify(template)
    assert proof["dates"]=={"R1":4,"R2":3}
    assert proof["supported"]==proof["complete"]==0 and len(proof["conditional"])==80
    assert proof["differences"]==186 and proof["exchanges"]==246 and len(proof["stages"])==12


@pytest.mark.parametrize("table,field,replacement",[
    ("support","weight",1),("complete","cells",-1),("exclusions","excluded","2014"),
    ("ticker_year","net",.01),("clock","entry_net",-1.),("clock","entry_out",.002),
    ("slices","net",1.),("differences","clean",None),("differences","b","Z"),
    ("exchange","gross",.005),("adjustment","N",0),("maxT","attempts",9),
    ("support","combined",1),("stage","year_sufficient",7),("stage","money",True),
    ("shapes","net_mass",1),("scores","book","other"),("fronts","sign_dd",True)])
def test_mutations(template,table,field,replacement):
    x=dict(template)
    x[table]=[dict(r) for r in template[table]]
    x[table][0][field]=replacement
    with pytest.raises((KeyError,ValueError,TypeError)):
        a.verify(x)


def positive_group(template):
    # A_J kept 20/25. Five names for 20 paired dates. Losing one name breaks support.
    from test_exact_s507 import encoded,fixture,exclude
    from exact_s507 import side,WEIGHT
    cells=fixture()
    key=("A_J","R1")
    info=dict(book=key[0],part=key[1],**m.labels()[key])
    data=dict(template)
    for k in ("cells","attrition","support","exclusions","shapes"):
        data[k]=[r for r in template[k] if (r["book"],r["part"])!=key]
    data["cells"].extend(dict(**info,**x) for x in encoded(cells))
    data["support"].append({**summary(cells),**info,"evidence":"b"*64})
    data["exclusions"].extend({**x,**info} for x in exclude(cells))
    for x in cells:
        data["attrition"].append(dict(**info,ticker=x.ticker,early=x.early,side=x.side,
                                      total=x.n,common=x.n,excluded=0))
    for stage,s in product(STAGES,(0,1)):
        n,t,mass,values=side(cells,s,stage)
        row=dict(**info,stage=stage,side=s,n=n,mass=mass,tickers=t,dates=n,net_mass=mass,
                 net=float(values[0]*WEIGHT) if mass else None)
        for j,k in enumerate(CASH):
            row["nominal_"+k]=str(values[j]) if mass else None
        data["shapes"].append(row)
    data["stage"]=[dict(r) for r in template["stage"]]
    record=next(r for r in data["stage"] if r["book"]=="A" and r["part"]=="R1")
    record.update(sufficient=1,year_sufficient=3)
    return data


def test_one_supported_contrast(template):
    f=positive_group(template)
    result=a.verify(f)
    assert result["supported"]==1 and result["complete"]==0
    point=next(x for x in result["conditional"] if x[0]==("A_J","R1"))
    assert point[1:5]==(20,20,1,None)


@pytest.mark.parametrize("col,value",[("opposite",2),("year",2016),("weight","3/4"),
                                        ("contribution_fee","1/1000"),("mean_gross","0")])
def test_one_supported_error(template,col,value):
    f=positive_group(template)
    f["cells"][0][col]=value
    with pytest.raises(ValueError):
        a.conditional(f,NAMES)
