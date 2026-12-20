"""Check 24 matched comparisons, 492 exclusions and exact weighted sums of the same charges."""
from fractions import Fraction as Q
import pandas as pd
from coverage_s606 import MATCHES,PARTS,require
from matched_s606 import extract,summary,SYMBOLS

SCHEMES=("original","fresh","exact")


def numerators(items,cells):
    sums=[[Q() for _ in SCHEMES] for _ in range(2)]
    for ticker,_,cell,side,*money in items:
        if (ticker,cell) not in cells:
            continue
        v=cells[ticker,cell]
        factor=Q(v[-1],v[side])
        for pos,x in enumerate(money[:3]):
            sums[side][pos]+=factor*Q(x)
    return sums


def audit(rows,tests,years,role):
    opposite={"author":"independent","independent":"author"}[role]
    result=[]
    require(set(tests)=={"all",*SYMBOLS,*map(str,years)},"set of omissions")
    grand=None
    check=[[Q() for _ in SCHEMES] for _ in range(2)]
    for omit in ["all",*SYMBOLS,*map(str,years)]:
        subset=[r for r in rows if r[0]!=omit and str(r[1].year)!=omit]
        s=summary(subset,opposite,omit=="all")
        require(s==tests[omit],"saved matched result")
        cells={(t,k):[l,r,n] for t,k,l,r,n in s["inventory"]}
        require(all(0<v[-1]==min(v[:2]) for v in cells.values()),"support")
        mass=s["weight"]
        totals=numerators(subset,cells)
        if omit=="all":
            grand=totals
        if omit in SYMBOLS:
            require(mass==sum(n for t,k,l,r,n in tests["all"]["inventory"] if t!=omit),"ticker mass")
            for side in range(2):
                for i,x in enumerate(totals[side]):
                    check[side][i]+=x
        if omit.isdigit():
            require(mass<=tests["all"]["weight"],"year mass")
        record=dict(omission=omit,weight=mass,cells=len(cells),stable=s["stable"])
        for side in ("left","right"):
            for key in ("dates","buys","papers"):
                record[side+"_"+key]=s[side][key]
                record["raw_"+side+"_"+key]=s["all_"+side][key]
        for j,key in enumerate(SCHEMES):
            row=s[key]
            if mass:
                x,y=[10000*totals[g][j]/mass for g in range(2)]
                gap=x-y
                require(gap==Q(int(row["num"]),int(row["den"])) and
                        [float(x),float(y),float(gap),int(gap>0)-int(gap<0)]==
                        [row[n] for n in ("m1","m2","D","sign")],"exact mean and sign")
            else:
                require(all(x is None for x in row.values()) and s["stable"] is None,"empty effect")
            record[key]=row["D"]
            record.update({key+"_"+k:v for k,v in row.items() if k!="D"})
        result.append(record)
    require(check==[[16*x for x in group] for group in grand],"numerator conservation")
    mass=tests["all"]["weight"]
    require(sum(tests[i]["weight"] for i in SYMBOLS)==16*mass and
            sum(tests[str(i)]["weight"] for i in years)<=(len(years)-1)*mass,"deletion bound")
    return result


def reconstruct(role,g,f,family):
    results=[]
    for a,b in MATCHES:
        for part,years in PARTS.items():
            rows=extract(f,g,a,b,part,role)
            for x in audit(rows,family["match"][f"{a}~{b}:{part}"],years,role):
                results.append(dict(a=a,control=b,part=part,**x))
    require(len(family["match"])==24 and len(results)==516,"matched coverage")
    return pd.DataFrame(results)
