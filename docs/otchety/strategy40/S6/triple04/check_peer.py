"""Intervals induced by the visible decimal places of three signed texts."""
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json

SHA = "0cbbf3cec1b9b00ac61eca6f9504b433496191d537632ae87851c9135b624fcb"


def need(ok,key):
    if not ok:
        raise ValueError(key)


def rows():
    raw = Path(__file__).with_name("peer01.jsonl").read_bytes()
    need(sha256(raw).hexdigest()==SHA,"peer01")
    start,end=map(json.loads,raw.splitlines())
    need(start["event"]=="START" and end["event"]=="PASS" and start["calls"]==end["calls"]==0,"chain")
    items=end["printed"]
    return items["S5/TRIPLE04.md"],items["S6/JOINT06.md"],items["S6/peer506/RESULT.md"]


class I:
    def __init__(self,x,y=None):
        if isinstance(x,str):
            word=x.replace("−","-").replace(",",".")
            u=Q(1,2*10**len(word.split(".")[1])) if "." in word else Q(0)
            self.lo,self.hi=Q(word)-u,Q(word)+u
        else:
            self.lo,self.hi=Q(x),Q(y if y is not None else x)
        need(self.lo<=self.hi,"limits")

    def __neg__(self):
        return I(-self.hi,-self.lo)

    def __add__(self,y):
        return I(self.lo+y.lo,self.hi+y.hi)

    def __sub__(self,y):
        return self+(-y)

    def __mul__(self,y):
        edges=[a*b for a in (self.lo,self.hi) for b in (y.lo,y.hi)]
        return I(min(edges),max(edges))

    def __truediv__(self,y):
        need(y.lo>0,"denominator")
        return self*I(1/y.hi,1/y.lo)

    def sign(self):
        if self.lo>0:
            return 1
        if self.hi<0:
            return -1
        raise ValueError("unresolved sign")


def equal_load(x,z,y,h):
    a,b,u,v = map(I,[x,z,y,h])
    need(min(b.lo,v.lo)>0,"positive exposure")
    # min(z,h) times the gap in earnings per exposure. Avoid using the same z twice.
    if b.hi<v.lo:
        return a-b*u/v
    if b.lo>v.hi:
        return a*v/b-u
    return I(min(b.lo,v.lo),min(b.hi,v.hi))*(a/b-u/v)


def get(table,*key):
    out=[r for r in table[1:] if r[:len(key)]==list(key)]
    need(len(out)==1,key)
    return out[0]


def check(t,j,r):
    n=len(t)
    need(n==8 and sum(len(q)-1 for q in t)==54,"coverage")
    matched=[]
    def same(value,result,sign=False):
        result=I(result) if isinstance(result,str) else result
        target=I(value)
        need(max(target.lo,result.lo)<=min(target.hi,result.hi),(value,float(result.lo),float(result.hi)))
        if sign:
            need(target.sign()==result.sign(),value)
        matched.append(value)

    def copies(a,b):
        need(len(a)==len(b),"lengths")
        for x,y in zip(a,b):
            need(x==y,(x,y))
            matched.append(x)

    keys=[]
    for case in t[0][1:]:
        key,change,delta,saved,net,xs,k=case
        kind,name=key.split()
        s5=kind.startswith("С5")
        mixed=kind=="С6‑06"
        control=kind[3:]+" "+("E_" if mixed else "")+name
        keys.append(key)
        same(net,I(delta)+I(saved),True)
        need(max(map(lambda u:I(u).sign(),[net,xs,k]))==-1,"REF loss")
        price=get(t[1],key)
        _,count,freq,gross,paid,diff,target,lack=price
        nominal=I(Q(float(Q(2000,2001)))) if s5 else I(1)
        scale=I(count)*nominal/I(1700)
        same(freq,I(count)/I(7))
        same(diff,I(paid)-I(gross),True)
        same(target,I(gross)-I(net)/scale,True)
        same(lack,-I(xs)/scale,True)
        if s5:
            own=get(r[1],name)
            same(count,own[1])
            same(gross,own[2])
            same(paid,I(10))
            same(change,count)
            same(saved,-I(10)*scale)
            same(delta,I(own[2])*scale)
            copies([net,xs,k],get(r[2],"E_"+name)[1:4])
            h=get(r[3],"E_"+name)
            ref=get(r[3],"E_REF")
            same(change,I(h[5])-I(ref[5]))
            same(k,I(get(r[0],name,"R1")[9])+I(get(r[0],name,"R2")[9]))
        else:
            direct=get(j[0],control)
            copies([delta,saved,net,xs,k],[direct[i] for i in [1,2,3,5,6]])
            same(change,I(get(j[9],control)[1])-I(get(j[9],"REF")[1]))
            if mixed:
                copies(price[1:2]+price[3:5],get(j[3],"E_"+name,"R")[2:5])
                same(target,get(j[6],"E_"+name)[6])
            else:
                copies([count,gross,paid],[get(j[9],control)[1],*get(j[10],control)[1:3]])
        g=get(r[3] if s5 else j[11],"E_"+name if s5 else control)
        base=get(r[3] if s5 else j[11],"E_REF" if s5 else "REF")
        need(all(I(g[i]).hi<I(base[i]).lo for i in range(1,5)),key)
    need(len(set(keys))==9,"keys")
    for line in t[2][1:]:
        for pos,part in enumerate(["R","R1","R2"]):
            a=get(j[14],line[0][3:],part)
            b=get(j[14],"REF",part)
            for i,column in enumerate([6,8]):
                value=equal_load(a[column],a[3],b[column],b[3])
                same(line[1+2*pos+i],value,True)
                need(value.hi<0,"normalized vs REF")
    comparisons=0
    for target in (t[3],t[4]):
        for line in target[1:]:
            name=line[0]
            same(line[3],I(line[1])+I(line[2]),True)
            if name.startswith("С5"):
                a,b=name[6:].split("/")
                rec=get(r[1],a)
                need(b==rec[5],b)
                copies(line[1:4],rec[6:9])
                need(line[6:]==["—"]*3,"no control X")
                continue
            key=name[3:] if name.startswith("С6") else name
            source=get(j[7],key)
            if target is t[3]:
                copies(line[1:5],[source[i] for i in (1,2,3,5)])
                need(line[5]=="—","no net")
            else:
                copies(line[1:6],source[1:6])
            a,b=key.split("/")
            ref=get(j[8],key[:3]+b)
            for i,part in enumerate(("R","R1","R2")):
                c=get(j[14],a,part)
                same(line[6+i],equal_load(c[8],c[3],ref[2+2*i],ref[1+2*i]),True)
                comparisons+=1
    for line in t[5][1:]:
        s=get(j[2],line[0])
        copies(line[1:],[s[1],*s[3:9]])
        same(get(t[0],"С6‑05 "+line[0])[4],I(line[3])-I(line[6]),True)
    for line in t[6][1:]:
        copies(line[1:],get(j[5],line[0])[1:])
        same(line[4],I(line[2])-I(line[3]),True)
        same(line[-1],I(line[4])+I(line[6])+I(line[8]),True)
    for line in t[7][1:]:
        a=get(j[13],line[0])
        copies(line[1:5],[a[i] for i in (2,4,3,5)])
        same(line[5],I(line[1])-I(line[2]))
        same(line[6],I(line[3])-I(line[4]))
    positive=lambda tab,i:sum(I(line[i]).sign()>0 for line in tab[1:])
    counts=(positive(t[0],2),positive(t[3],1),positive(t[1],3),9-positive(t[1],5))
    need(counts==(3,4,7,3),counts)
    return dict(rows=54,cells=len(matched),vs_REF=36,control_X=comparisons,counts=counts)


if __name__=="__main__":
    print(check(*rows()))
