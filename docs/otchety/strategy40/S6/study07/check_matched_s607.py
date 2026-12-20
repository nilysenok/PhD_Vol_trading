"""Check both outcomes including exact weighted numerators and fixed-cell ceilings."""
from fractions import Fraction as Q
from collections import defaultdict
import pandas as pd
from coverage_s607 import MATCHES,PARTS,require
from matched_s607 import extract,summary,SYMBOLS,AXES,METHODS


def numerator(groups,axis):
    # The independent computation sums equal-weight cell averages.
    offset=4 if axis=="net" else 8
    totals=[[Q() for _ in METHODS] for _ in range(2)]
    upper=[Q() for _ in METHODS]
    favorable=[0 for _ in METHODS]
    for sides in groups.values():
        sizes=list(map(len,sides))
        w=min(sizes)
        if not w:
            continue
        for j in range(len(METHODS)):
            scores=[]
            for i,group in enumerate(sides):
                v=[Q(r[offset+j]) for r in group]
                totals[i][j]+=w*sum(v)/sizes[i]
                scores.extend(v)
            favorable[j]+=w*int(sum(scores[:sizes[0]])*sizes[1]>sum(scores[sizes[0]:])*sizes[0])
            scores.sort(reverse=True)
            k=sizes[0]
            upper[j]+=w*(sum(scores[:k])/k-sum(scores[k:])/sizes[1])
    return totals,upper,favorable


def audit(rows,tests,years,role):
    opposite={"author":"independent","independent":"author"}[role]
    result=[]
    require(set(tests)=={"all",*SYMBOLS,*map(str,years)},"omissions")
    balances=defaultdict(Q)
    for omit in ["all",*SYMBOLS,*map(str,years)]:
        subset=[r for r in rows if r[0]!=omit and str(r[1].year)!=omit]
        s=summary(subset,opposite,omit=="all")
        require(s==tests[omit],"saved matched result")
        groups=defaultdict(lambda:[[],[]])
        for r in subset:
            groups[r[0],r[2]][r[3]].append(r)
        mass=sum(min(map(len,x)) for x in groups.values())
        require(mass==s["weight"] and mass<=tests["all"]["weight"],"overlap mass")
        if omit in SYMBOLS:
            require(mass==sum(n for t,k,l,r,n in tests["all"]["inventory"] if t!=omit),"ticker mass")
        base=dict(omission=omit,weight=mass,cells=sum(1 for g in groups.values() if all(g)))
        for side in ("left","right"):
            for key in ("dates","buys","papers"):
                base[side+"_"+key]=s[side][key]
                base["raw_"+side+"_"+key]=s["all_"+side][key]
        for tag in AXES:
            totals,upper,favorable=numerator(groups,tag)
            record=dict(base,axis=tag,stable=s[tag]["stable"])
            for j,key in enumerate(METHODS):
                row=s[tag][key]
                l,r=[t[j] for t in totals]
                require(row["sums"]==[str(l),str(r)] and upper[j]>=l-r,"effect or bound")
                if omit=="all" or omit in SYMBOLS:
                    for side,num in enumerate([l,r,l-r]):
                        balances[tag,key,side]+=num*(-16 if omit=="all" else 1)
                if mass:
                    x,y=10000*l/mass,10000*r/mass
                    gap=x-y
                    require([float(x),float(y),float(gap),int(gap>0)-int(gap<0)]==
                            [row[n] for n in ("m1","m2","D","sign")],"exact mean and sign")
                else:
                    require(all(row[k] is None for k in ("m1","m2","D","sign")) and
                            s[tag]["stable"] is None,"empty effect")
                record[key]=row["D"]
                record[key+"_positive_mass"]=favorable[j]
                record[key+"_upper"]=float(upper[j]*10000/mass) if mass else None
                record[key+"_left"]=str(l)
                record[key+"_right"]=str(r)
                record.update({key+"_"+k:row[k] for k in ("sign","m1","m2")})
            result.append(record)
    require(len(balances)==18 and not any(balances.values()),"numerator conservation")
    mass=tests["all"]["weight"]
    require(sum(tests[i]["weight"] for i in SYMBOLS)==16*mass and
            sum(tests[str(i)]["weight"] for i in years)<=(len(years)-1)*mass,"deletion bound")
    return result


def reconstruct(role,g,f,family):
    results=[]
    for a,b in MATCHES:
        for part,years in PARTS.items():
            rows=extract(f,g,a,b,part)
            for x in audit(rows,family["match"][f"{a}~{b}:{part}"],years,role):
                results.append(dict(a=a,control=b,part=part,**x))
    require(len(family["match"])==24 and len(results)==1032,"matched coverage")
    return pd.DataFrame(results)
