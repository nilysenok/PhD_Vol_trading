"""Model-free public-table checks on generated counts, empty books and one-ulp cases."""
from fractions import Fraction
from itertools import permutations,combinations
import math
import pandas as pd
import pytest
from cash503 import DAYS,BOOKS,TARGET,signs
from paths503 import graph
from support503 import PARTS,PREFIXES,BASE,COMPARISONS,validate,nested,decomposed
from check503 import audit


def cell(x=Fraction(),n=20,parties=5,count=1):
    r=dict(cells=count,common=count,weight=n,num=str(x.numerator),den=str(x.denominator),
           sign=(x>0)-(x<0),contrast=float(x),status="SUPPORTED" if n>=20 and parties>=5 else "INSUFFICIENT")
    for p in ("yes_","no_"):
        for tag in ("raw_","matched_"):
            for name,v in (("n",n),("dates",n),("tickers",parties)):
                r[p+tag+name]=v
        r[p+"loss"]=0. if n else None
    if not n:
        r.update(num=None,den=None,sign=None,contrast=None)
    return r


@pytest.mark.parametrize("n,k",[(20,5),(19,5),(20,4),(25,12)])
def test_support(n,k):
    r=cell(n=n,parties=k)
    assert validate(r)==0
    with pytest.raises(ValueError):
        validate(dict(r,status="INSUFFICIENT" if r["status"]=="SUPPORTED" else "SUPPORTED"))


def test_empty():
    r=cell(n=0,parties=0,count=0)
    assert validate(r) is None
    for key in ("num","sign","den","contrast"):
        with pytest.raises(ValueError):
            validate(dict(r,**{key:0}))


def test_split():
    x,y=Fraction(1,7),Fraction(-1,5)
    total=(20*x+10*y)/30
    rows=dict(CP=cell(total,30,7,2),CP_direct=cell(x),CP_reverse=cell(y,n=10))
    assert not decomposed(rows)
    rows["CP"]=cell(Fraction(float(total)),30,7,2)
    with pytest.raises(ValueError):
        decomposed(rows)


def test_refinement():
    base=cell()
    fine=cell(count=2)
    nested(base,fine)
    for key in ("weight","cells","yes_raw_n","no_matched_dates"):
        with pytest.raises(ValueError):
            nested(base,dict(fine,**{key:0 if key=="cells" else 21}))


@pytest.mark.parametrize("n",[16,128])
def test_permutations(n):
    rows=[[.25]*7,[0.]*7,[-.25]*7]
    top,flat,bottom=signs(rows,[1]*7,n)
    assert top==(1,2,.25)
    assert flat==(n,n,0.) and bottom==(n,n,-.25)


def matrix():
    values={b:dict.fromkeys(TARGET,1.) for b in BOOKS}
    values["Q"]["sh"]=math.nextafter(1.,2.)
    rows=[]
    for group in (DAYS,("E_REF",*("E_"+d for d in DAYS))):
        for a,b in permutations(group,2):
            edge=b=="Q"
            r=dict(a=a,b=b,status="AGREE",author=edge,independent=edge,unanimous=edge)
            for k in TARGET:
                r["author_"+k]=r["independent_"+k]=str(Fraction(values[b][k])-Fraction(values[a][k]))
            rows.append(r)
    return pd.DataFrame(rows),values


def test_exact_order():
    edges,values=matrix()
    assert graph(edges,values)==0
    edges.loc[edges.a=="Q","independent_sh"]="0"
    with pytest.raises(ValueError):
        graph(edges,values)


def blank():
    cash=dict.fromkeys("net xs fee rf gn gi b dv buy sell u forced open_day loss profit".split(),0.)
    years=list(map(str,range(2015,2022)))
    firms=["T"+str(i) for i in range(17)]
    zero=cell(n=0,parties=0,count=0)
    zero.update(left=0,right=0)
    partners=[*BASE.items(),*((k,v) for k in "ABC" for v in (k+"R","Q")),
              *combinations("ABC",2),*((k+"R",v) for k in "ABC" for v in (k+"P","Q")),("CP","Q")]
    pairs=[(p+a,p+b) for a,b in partners for p in PREFIXES]+[
        ("E_"+k,v) for k in DAYS for v in (k,"E_REF")]
    primary={"gate_"+k:0 for k in ("sh","positive","w5","dd","measure")}
    targets={"target_"+k:int(v<=1.) for k,v in TARGET.items()}
    w=matrix()
    sizes=[(p,len(pd.bdate_range(l,r))*17) for p,l,r in
           [("R1","2015-01-01","2018-12-31"),("R2","2019-01-01","2021-12-30")]]
    tables=dict(
        dominance=w[0],
        scores=[dict(book=b,**primary,**targets,**w[1][b],w5=0,**{"sh_"+y:0 for y in years},
                superior="Q" if b in DAYS[1:] else "",dominated=int(b in DAYS[1:])) for b in BOOKS],
        margins=[dict(book=b,**{k:w[1][b][k]-v for k,v in TARGET.items()}) for b in BOOKS],
        ticker_year=[dict(book=b,year=y,t=a,**cash) for b in BOOKS for y in years for a in firms],
        clock=[dict(book=b,part=r,entry_net=0,entry_out=0,financial_out=0,k=0,reduced=0,
                    net=0,x=0,fee=0,funding=0,n=0,clean=0) for b in BOOKS for r in PARTS],
        slices=[dict(book=b,label=k,group=g,dates=d,**cash) for b in BOOKS for k,g,d in
                [("R","total",1765),("R1","part",1008),("R2","part",757),
                 *((y,"year",252+int(y=="2021")) for y in years)]],
        differences=[dict(cash,a=a,b=b0,part=r,gross=0,k=0,reduced=0,clean=0)
                     for a,b0 in pairs for r in ("R",*PARTS)],
        moves=pd.DataFrame(columns="a b part n state net plus minus".split()),
        composition=pd.DataFrame(columns="book combined alone net n".split()),
        support=[dict(book=p+b,part=r,**zero) for b in COMPARISONS for p in PREFIXES for r in PARTS],
        exclusions=[dict(book=p+b,part=r,excluded=k,net=v,x=v,**zero) for b in COMPARISONS
                    for p in PREFIXES for r in PARTS for k in firms+(years[:4] if r=="R1" else years[4:])
                    for v in [None if b.endswith(("_visits","_direct","_reverse")) else 0]],
        windows=[dict(part=r,t=t,state="MISSING",n=n) for r,n in sizes for t in (10,20,30,40)],
        opportunity=[dict(part=r,book=b,t=0,rule="NO_EVENT",n=n) for r,n in sizes for b in DAYS],
        rights=pd.DataFrame(columns="book part night n fills".split()),
        funnel=[dict(book=p+b,part=r,n=n,reason="BASE_NO_EVENT",side_n=0,base_n=0,side_net=0,
                     base_net=0,reverse_net=0,reverse_n=0) for b in BASE for p in PREFIXES for r,n in sizes],
        orders=pd.DataFrame(columns="book part nx ny n flip between after side_n side_net base_n base_net".split()),
        record=pd.DataFrame(columns="book part grid hit n CQ_n CP_n CQ_net CP_net".split()),
        stage=[dict(book=p+b,part=r,coverage="INSUFFICIENT",visits="INSUFFICIENT",sign=None,
                    visits_sign=None,record_coverage=False,money=False,pooled=False,simple=False,
                    evening=False,reference=0,target=sum(targets.values()),net=0,x=0,k=0,clean=0)
               for b in "ABC" for p in PREFIXES for r in PARTS])
    tables["maxT"]=tables["search"]=[dict(book=b,masks=n,n=n,nmax=n,holm=1.,observed=0.,
            attempts=42,N=42,guard=1.,search=1.) for n in (16,128) for b in "ABC"]
    return {k:pd.DataFrame(v) for k,v in tables.items()}


def test_empty_books():
    report=audit(blank(),42)
    assert report["numeric"]>12000 and not report["peak"]
    assert report["windows"]["R1"]["first"]==0 and report["coordinate_sign_differences"]==0
    assert len(report["support"])==60 and len(report["money"])==12
