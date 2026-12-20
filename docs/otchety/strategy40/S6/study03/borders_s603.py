"""Descriptive checks on saved states only. No raw prices in any output."""
from collections import Counter
from fractions import Fraction
from math import fsum,isfinite
import json

from measure_s603 import require,PATHS,location,pd


def decode(text,j):
    values=json.loads(text)
    require(type(j) is int and -1<=j<=45 and isinstance(values,list),"anchor")
    require(len(values)==(0 if j<0 else 47-j),"missing trace")
    q,z=[],[]
    for i,entry in enumerate(values,j):
        require(type(entry) is list and len(entry)==5,"record")
        k,a,b=entry[0],entry[3],entry[4]
        require(type(k) is int and k==i,"order")
        require(all(type(x) is int and x in (-1,0,1) for x in (a,b)),"class")
        q.append(a)
        z.append(b)
    return q,z


def changes(values):
    require(values,"empty path")
    seq=list(zip(values,values[1:]))
    first=values.index(0) if 0 in values else -1
    last=values[-1]
    result=dict(initial=values[0],final=last,hit=first>=0)
    for k,side in (("low",-1),("high",1)):
        result["jump_"+k]=(-side,side) in seq
        result["exit_"+k]=(0,side) in seq
        result["outside_"+k]=first>=0 and last==side
        result["jump_first_"+k]=(-side,side) in seq[:first if first>=0 else None]
    result["reentered"]=last==0 and any(x==0 and y!=0 for x,y in seq)
    return result


def events(frame,prefix):
    require(len(frame)==len(prefix) and frame.source_id.is_unique and
            frame.source_id.equals(prefix.source_id),"keys")
    counts=Counter()
    for x,raw in zip(frame.itertuples(),prefix.trace):
        part="R1/" if x.den.year<=2018 else "R2/"
        q,z=decode(raw,x.j)
        if not x.BASE:
            continue
        require(x.ALL and x.BOUNCE and q and z and q[0]==z[0]==-1 and x.F<=x.C46<=x.U,"base")
        boundary="F" if x.F==x.C46 else "U" if x.U==x.C46 else "inside"
        group="both" if x.C and x.EQ else "C" if x.C else "EQ" if x.EQ else "none"
        counts[part+"base"]+=1
        counts[part+"boundary/"+boundary+"/"+group]+=1
        counts[part+"anchor/"+str(x.j)+"/"+group]+=1
        counts[part+"quarter/"+str(x.quarter)+"/"+group]+=1
        w=Fraction(x.max_share)
        require(0<w<=1,"mass")
        bucket=next(k for k in (10,25,50,75,100) if w*100<=k)
        counts[part+"weight/"+str(bucket)+"/"+group]+=1
        for name,path,idx,side,right in (("Q",q,x.first_q,x.q_side,x.C),("Z",z,x.first_z,x.z_side,x.EQ)):
            result=changes(path)
            require(path[-1]==side and (side==0)==right and
                    idx==(x.j+path.index(0) if 0 in path else -1),"final class")
            base=part+name+"/"
            counts[base+"final/"+str(side)]+=1
            for key,yes in result.items():
                if type(yes) is bool and yes:
                    counts[base+key]+=1
            for previous,now in zip(path,path[1:]):
                counts[base+"transition/"+str(previous)+"/"+str(now)]+=1
    return dict(counts)


def concentration(daily):
    require(not daily.duplicated(["i","d","t"]).any() and set(daily.i)==set(range(11)),"books")
    by={}
    for i,rows in daily.groupby("i"):
        cells=rows.groupby("d")
        require(cells.size().eq(17).all(),"full calendar")
        by[PATHS[i]]={field:cells[field].agg(fsum)*100/17 for field in ("net","xs")}
    result={}
    for name in PATHS:
        for ref in (None,"REF") if name!="REF" else (None,):
            for field,amount in by[name].items():
                key=(name if not ref else name+"-REF")+"/"+field+"/"
                x=amount if not ref else amount-by[ref][field]
                require(x.index.equals(by["REF"][field].index) and all(map(isfinite,x)),"values")
                for part,values in (("R",x),("R1",x[x.index<"2019"]),("R2",x[x.index>="2019"])):
                    require(len(values),"part")
                    money=fsum(values)
                    result[key+part]=[money,max(values),min(values),money-max(values),money-min(values)]
    return result


def agree(left,right):
    x,y=left["days"],right["days"]
    require(left["paths"]==right["paths"] and set(x)==set(y) and len(x)==126,"structure")
    require(all(len(x[k])==len(y[k])==5 for k in x),"amount length")
    worst=max(abs(u-v) for k in x for u,v in zip(x[k],y[k]))
    require(worst<=2.e-10,"date extrema")
    return worst


def examples():
    trace=[[i,"","",a,-a] for i,a in enumerate((-1,1,0,-1,1,0,1,-1),39)]
    q,z=decode(json.dumps(trace),39)
    require(decode("[]",-1)==([],[]),"no event")
    for path in (q,z):
        flags=changes(path)
        require(flags["jump_high"] and flags["jump_low"] and flags["exit_low"] and flags["exit_high"]
                and flags["hit"] and not flags["reentered"],"both edges")
    require(changes(q+[0])["reentered"] and not changes([-1,1,-1])["hit"],"jump is not a touch")
    for broken in (trace[:-1],trace[::-1],[trace[1]]*8,
                   [*trace[:-1],[46,"","",-1,None]],[*trace[:-1],[46,"","",True,1]]):
        try:
            decode(json.dumps(broken),39)
        except (ValueError,RuntimeError,AssertionError):
            continue
        raise AssertionError("invalid trace accepted")
