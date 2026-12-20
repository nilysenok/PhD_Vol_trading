"""Chronological counterpart with exact rational rolling sums."""
from collections import deque
from fractions import Fraction
from math import isfinite
from fields_s605 import blank,SLOTS,WINDOWS


def schedule(rows):
    by_minute={}
    earliest=600
    for m,*fields in rows:
        if type(m)!=int or not earliest<=m<=1060 or not all(map(isfinite,fields)):
            raise ValueError("invalid row")
        o,h,l,c,v=fields
        if not (l>0 and l<=o<=h and l<=c<=h and v>=0):
            raise ValueError("quotes")
        by_minute[m]=h,l,c,v
        earliest=m+10
    seq=[by_minute.get(m) for m in range(600,1070,10)]
    marks=[2 if x is None else int(x[-1]==0) for x in seq]
    r=blank()
    for k,index in SLOTS.items():
        r["local_"+k]=all(marks[n]==0 for n in index)
    failures=[]
    for a,b in WINDOWS.values():
        failure=next((k for k in range(a,b+1) if marks[k]),-1)
        failures.append(failure)
    r.update(missing=marks.count(2),zero=marks.count(1),first_bad=failures[4])
    return seq,r,[[k for k in range(47) if marks[k]==n] for n in (2,1)]+[failures]


class Moving:
    def __init__(self):
        self.items=deque()
        self.cost=self.mass=0

    def add(self,num,den):
        self.items.append((num,den))
        self.mass+=den
        self.cost+=num

    def pop(self):
        num,den=self.items.popleft()
        self.mass-=den
        self.cost-=num
        return num,den

    @property
    def price(self):
        return self.cost/self.mass


def compare(a,b):
    if a==b:
        return 0
    return 1 if a>b else -1


def solve(tape):
    seq,r,defects=schedule(tape)
    if any(v is None or v[3]==0 for v in seq):
        return r,defects,[]
    floor=min(x[1] for x in seq[:12])
    u=max(x[0] for x in seq[:12])
    j=max(x[0] for x in seq[24:30])
    lj=min(x[1] for x in seq[24:30])
    r.update(F=floor,U=u,J=j,LJ=lj)
    if not u>floor:
        r["state"]="FLAT"
        return r,defects,[]
    width=Fraction(float(u))-Fraction(float(floor))
    mid=Fraction(float(floor))+width/2
    day,left,right=Moving(),Moving(),Moving()
    drop=enter=0
    records=[]
    prev={}
    for policy in "ABC":
        for key in ("first","last","up","back"):
            r[key+"_"+policy]=-1 if key in ("first","last") else 0
    for i,bar in enumerate(seq):
        high,low,c,v=(Fraction(float(n)) for n in bar)
        item=((high+low+c)*v/3,v)
        day.add(*item)
        if i<23:
            continue
        if i<=28:
            left.add(*item)
            continue
        removed=""
        if i>=35:
            left.pop()
            middle=right.pop()
            tmp=abs(left.price-right.price)
            if i==35:
                r["omit23"]=str(left.price)
                r["no23_c"]=compare(left.price,mid)*compare(old_y,mid)==-1
                reduced=abs(left.price-old_y)
            removed=str(tmp)
            drop+=tmp-last
            left.add(*middle)
        right.add(*item)
        if i<34:
            continue
        if not (len(left.items)==len(right.items)==6):
            raise ValueError("window length")
        w,x,y=day.price,left.price,right.price
        gap=abs(x-y)
        records.append((i,str(w),str(x),str(y),removed))
        signs={"A":(compare(c,u),compare(c,w)),"B":(compare(c,u),compare(c,j)),
               "C":(compare(x,mid),compare(y,mid))}
        for name,(s1,s2) in signs.items():
            ok=s1==s2==1
            if i==34:
                r["side_"+name]=3*s1+s2
                r[name.lower()]=(s1,s2) in [(-1,1),(1,-1)]
            else:
                r["up_"+name]+=int(ok and not prev[name])
                r["back_"+name]+=int(not ok and prev[name])
                if ok:
                    if r["first_"+name]==-1:
                        r["first_"+name]=i
                        if name=="A":
                            r.update(fall=c<=last_w,move=compare(c,last_close))
                    r["last_"+name]=i
            prev[name]=ok
        if i==34:
            initial=gap
            old_y=y
            r.update(W34=str(w),X34=str(x),Y34=str(y),zones=3*compare(lj,floor)+compare(j,u))
        else:
            enter+=gap-tmp
        if i==45:
            au,ad=signs["A"]
            r["W45"]=str(w)
        last,last_w,last_close=gap,w,c
    for k,change in (("A",min(c-Fraction(float(u)),c-w)),
                     ("B",c-Fraction(float(max(u,j)))),("C",c-mid)):
        r["band_"+k]=0 if change<=0 else (1 if change<=width/2 else 2)
        r["h_"+k]=str(change/width)
    r.update(ALL=True,state="READY",AU=au==1 and signs["A"][0]==1,AD=ad==1 and signs["A"][1]==1,
             BU=signs["B"][0]==1,BJ=signs["B"][1]==1,CM=mid<c,CX=mid<x,CY=mid<y,
             W46=str(w),X46=str(x),Y46=str(y),old=str(initial/width),new=str(gap/width),
             delta_X=str((x-mid)/width),delta_Y=str((y-mid)/width),s=gap<initial,no23_s=gap<reduced,
             drop=str(drop/width),enter=str(enter/width),out_only=gap<initial and enter>=0)
    r.update(AJ=r["AU"] and r["AD"],AF=r["a"] and prev["A"],BF=r["BU"] and r["BJ"],
             CF=r["CM"] and r["CX"] and r["CY"])
    r.update(CG=r["c"] and r["CF"],CS=r["s"] and r["CF"])
    r.update(A=r["AF"] and r["AJ"],B=r["b"] and r["BF"],C=r["CG"] and r["CS"])
    return r,defects,records
