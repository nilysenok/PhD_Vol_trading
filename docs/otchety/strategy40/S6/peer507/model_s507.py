"""Contract derived only from S5/report07/UNITS and the three header descriptions."""
from fractions import Fraction as Q
import json
import hashlib
from itertools import product
import math
import re

HEAD="622225da8582cf35d4d177b8933a6e4f16511e65a7fa0a1b876d49aba74b54b0"
UNITS="86247d1631176e3afa81214bed8b4d74f5c79468787c3e9f52d8e2784c034119"
WEIGHT=Q(float(Q(2000,2001)))
DAY="Q A B C AJ BY AR BR CR A2 B2 C2".split()
BOOKS=["REF118","E_REF",*DAY,*("E_"+p for p in DAY)]
REQUIRED={"A":"J N F Q R 2","B":"Q T R 2","C":"Q F R 2"}
ADDITIONAL={"A":"L H","B":"I H","C":"L K"}
CONTROLS={"A":("AJ","Q","AR","A2"),"B":("BY","Q","BR","B2"),"C":("Q","CR","C2")}
MAIN={"A":"AJ","B":"BY","C":"Q"}
PARTS={"R1":(2015,2016,2017,2018),"R2":(2019,2020,2021)}
YEARS=PARTS["R1"]+PARTS["R2"]
COLUMNS=set(("adjustment attrition barriers cells clock complete components composition dd delay "
             "differences dividends exchange exclusions fronts funds funnel gap hours intersections "
             "loss_pairs margins maxT maxima moves opportunity path reserve rights risk scores season "
             "shapes slices stage stages support tail targets ticker_year timing trades units windows").split())


def check(ok,why):
    if not ok:
        raise ValueError(why)


def natural(x):
    check(type(x) is int and x>=0,"nonnegative integer")
    return x


def flag(x):
    check(type(x) is bool,"boolean")
    return x


def real(x):
    check(type(x) in (float,int) and math.isfinite(x),"real")
    return x


def same(x,y,label):
    check(abs(real(x)-real(y))<=2.e-12,label)


def ratio(x):
    check(isinstance(x,str) and re.fullmatch(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?",x),"fraction")
    f=Q(x)
    check(x==str(f),"unreduced fraction")
    return f


def index(rows,keys):
    result={}
    for row in rows:
        k=tuple(row[f] for f in keys)
        check(k not in result,("duplicate",keys,k))
        result[k]=row
    return result


def layouts(doc):
    check(doc["event"]=="SUCCESS" and doc["calls"]==0 and doc["tables"]==132,"header receipt")
    refs,cache=doc["index"],doc["columns"]
    check(set(refs)=={"cash","positive","matrix"} and len(cache)==46,"header families")
    check(all(set(v)==COLUMNS for v in refs.values()),"44 names")
    keys={v for t in refs.values() for v in t.values()}
    check(keys==set(cache) and all(re.fullmatch("[0-9a-f]{64}",h) for h in keys),"header references")
    check(all(len(x)==len(set(x)) and all(isinstance(k,str) and k for k in x)
              for x in cache.values()),"header keys")
    forms={k:{name:tuple(cache[h]) for name,h in z.items()} for k,z in refs.items()}
    for k in COLUMNS:
        count=len({v[k] for v in forms.values()})
        check(count==(3 if k=="trades" else 1),("header drift",k))
    for k,n in (("cash",5),("positive",61),("matrix",55)):
        check(len(forms[k]["trades"])==n,"trade shape")
    return forms


def verified_text(headers,units):
    check(hashlib.sha256(headers).hexdigest()==HEAD and hashlib.sha256(units).hexdigest()==UNITS,"contract pins")
    return layouts(json.loads(headers.splitlines()[-1]))


def labels():
    result={}
    for prefix,kind,part in product(("","E_"),REQUIRED,PARTS):
        for req,group in ((True,REQUIRED),(False,ADDITIONAL)):
            for letter in group[kind].split():
                key=kind+"_"+letter
                c=(kind+letter if letter in ("R","2") else
                   "AJ" if key in ("A_J","A_N","A_F") else
                   "BY" if key=="B_T" else "B" if key=="B_H" else "Q")
                result[prefix+key,part]=dict(label=key,combined=bool(prefix),required=req,
                                             sides=2,control=prefix+c)
    check(len(result)==80,"condition keys")
    return result


def pairings():
    required=set()
    extra=set()
    for prefix in ("","E_"):
        for centre,controls in CONTROLS.items():
            required.update((prefix+centre,prefix+b) for b in controls)
        extra.update((prefix+a,prefix+b) for a,b in
                     (("AJ","Q"),("BY","Q"),("AR","A2"),("BR","B2"),("CR","C2"),
                      ("A","B"),("A","C"),("B","C")))
    required.update(("E_"+a,"E_REF") for a in MAIN)
    exchange=required|extra
    full=exchange|{("E_"+a,"E_REF") for a in DAY}|{("E_"+a,a) for a in DAY}
    check((len(required),len(exchange),len(full))==(25,41,62),"pair counts")
    return required,exchange,full


def status(rows):
    if any(t["status"]=="SUPPORTED" and t["sign"]<=0 for t in rows):
        return "REJECT"
    if any(t["status"]=="INSUFFICIENT" for t in rows):
        return "INSUFFICIENT"
    if any(not t["agreement"] for t in rows):
        return "UNSTABLE"
    return "POSITIVE"


def tests(annual,dates,attempts=None):
    """Integer contrasts and exact rational daily scores for both common sign grids."""
    if attempts is not None:
        check(natural(attempts)>0,"search attempts")
    check(set(annual)==set(MAIN) and set(dates)==set(PARTS),"testing universe")
    check(all(natural(d)>0 for d in dates.values()),"empty part")
    check(all(set(x)==set(YEARS) for x in annual.values()),"annual grid")
    lookup={name:[round(real(by[y])*10**12) for y in YEARS] for name,by in annual.items()}
    output={}
    for grouping in ((0,1,2,3,4,5,6),(0,0,1,1,2,2,3)):
        size=1<<(1+max(grouping))
        samples=[]
        for mask in range(size):
            signs=[1-2*((mask>>b)&1) for b in grouping]
            t={}
            for name,v in lookup.items():
                x=[a*b for a,b in zip(v,signs)]
                t[name]=min(Q(sum(x[:4]),dates["R1"]),Q(sum(x[4:]),dates["R2"]))/10**12
            samples.append(t)
        observed=samples[0]
        n={a:sum(t[a]>=observed[a] for t in samples) for a in observed}
        adjusted=0
        for rank,a in enumerate(sorted(n,key=lambda j:(n[j],j))):
            adjusted=max(adjusted,min(size,(3-rank)*n[a]))
            high=sum(max(t.values())>=observed[a] for t in samples)
            check(1<=n[a]<=high<=size,"adjustment order")
            output[a,size]=dict(n=n[a],nmax=high,observed=float(observed[a]),holm=adjusted/size,
                    raw=n[a]/size,maxT=high/size,search=None if attempts is None else min(1.,attempts*n[a]/size),
                    binary=None if attempts is None else (20*attempts-1).bit_length())
    return output
