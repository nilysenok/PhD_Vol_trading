"""Static peer review. Constructed prices, Gregorian dates, no input tables."""
import calendar
from collections import defaultdict, Counter
from datetime import date, timedelta
from fractions import Fraction as F
from itertools import combinations

A = [(102,105,101,99,99,103,103,103),(105,101,99,99,99,103,103,103),
     (98,101,97,97,97,99,99,99),(98,101,99,97,97,103,103,103),
     (102,101,99,99,99,103,102,103),(102,101,99,99,99,103,103,102)]
B = [(94,99,95.5,99.75,98,99.5,99.5),(95.5,99.75,94,99,98,99.5,99.5),
     (94,99,95.5,99.75,98,99.5,99),(94,99,95.5,99.75,99.5,99.5,99.5),
     (94,99,95.5,99.75,98,99,99),(96,100,96,100,98,99.5,99.5)]
C = [(102,104,101,101,103),(104,102,101,101,103),
     (102,101,103,103,103),(102,101,103,103,102),(100,101,101,101,103)]
WITNESS = {
    "A_J":(1,5), "A_N":(1,5), "A_F":(1,6), "A_Q":(1,2), "A_R":(1,2), "A_2":(1,2),
    "B_Q":(7,11), "B_T":(7,11), "B_R":(7,8), "B_2":(7,8),
    "C_Q":(13,14), "C_F":(13,14), "C_R":(13,14), "C_2":(13,14),
    "A_L":(3,4), "A_H":(1,2), "B_I":(7,10), "B_H":(7,9), "C_L":(13,14), "C_K":(15,16)}
CODES = "Q A B C AJ BY AR BR CR A2 B2 C2".split()


def weekdays(y,m):
    days = [date(y,m,k) for k in range(1,calendar.monthrange(y,m)[1]+1)]
    return [d for d in days if d.weekday()<5][:(20 if m%2==0 else None)]


def trial():
    # Outside the six closes, only daily extrema and last close matter.
    dates = [d for y in range(2014,2022) for m in range(1,13) for d in weekdays(y,m)]
    cells = defaultdict(lambda:(97,97,97))
    tests = []
    for y in range(2015,2022):
        for k,m in enumerate(range(1,13,2)):
            d0 = next(d for d in weekdays(y,m) if d.day>=10 and d.weekday()==2)
            for i in range(17):
                base,size = (0,6) if i<6 else (6,6) if i<12 else (12,5)
                j = base+(i-base+k)%size+1
                t = (i+6*(y-2015))%17
                for v in (0,1):
                    d = d0+timedelta(days=14*v)
                    assert d.month==m and d in dates
                    prior = len(tests)
                    def put(n,h,l=97,c=97):
                        day = d-timedelta(days=n)
                        assert day in dates and l<=min(97,c)<=max(c,97)<=h
                        assert (day,t) not in cells
                        cells[day,t] = (h,l,c)
                    e = 99
                    if j<=6:
                        w,h,*p = A[j-1]
                        put(9,w)
                        put(2,h)
                    elif j<=12:
                        low,z,l,e,*p = B[j-7]
                        put(9,97,low)
                        put(5,104,96 if j==12 else 95.5,z)
                        put(2,101,l)
                        p.extend((103,103,103))
                    else:
                        h,u,*q = C[j-13]
                        if v==0:
                            old = (y,m-1) if m>1 else (y-1,12)
                            first = weekdays(*old)[0]
                            put((d-first).days,h)
                        put(9,101)
                        put(2,u)
                        p = [99,99,99,*q]
                        if j==14 and v==1:
                            p[-1] = 103.5
                    put(1,100,97,e)
                    put(0,max(97,*p),min(97,*p))
                    tests.append((d,t,j,v,p))
                    assert len(tests)==prior+1
    assert len(tests)==1428 and len({(d,t) for d,t,*_ in tests})==1428
    for d,t,j,v,p in tests:
        index = dates.index(d)
        now = d-timedelta(days=d.weekday())
        week = [u for u in dates if now-timedelta(days=7)<=u<now]
        last = d.replace(day=1)-timedelta(days=1)
        month = [u for u in dates if u.replace(day=1)==last.replace(day=1)]
        assert len(week)==5 and len(month)==20
        def stats(days):
            high,low,c = zip(*(cells[day,t] for day in days))
            return max(high),F(max(high)+min(low)+c[-1])/3
        W,T = stats(week)
        R,V = stats(dates[index-5:index])
        M = stats(month)[0]
        N = stats(dates[index-20:index])[0]
        U,_,P = cells[dates[index-1],t]
        J = max(U,cells[dates[index-2],t][0])
        assert U==100 and N>=J
        if j<=6:
            assert W==A[j-1][0] and R==J
        elif j<=12:
            assert W==R==104 and (T,V)==([(99,99.75),(99.75,99)]+[(99,99.75)]*3+[(100,100)])[j-7]
        else:
            assert M==C[j-13][0] and N==[(104,104),(102,103),(101,103),(101,103),(101,103)][j-13][v]
        yield d,t,j,v,resolve(p,W,T,M,R,V,N,J,P)


def resolve(p,W,T,M,R,V,N,J,P,o=97,U=100):
    def first(h):
        return next((i for i,c in enumerate(p,1) if c>h),7)
    def q(h):
        i = first(h)
        return o<=h and i<=5 and p[i]>h and p[-1]>h
    a,j = first(W),first(U)
    def early(t):
        return q(U) and p[0]<=t and first(t)<j
    z = dict(Q=q(U),A=q(W),AJ=o<=W and a<=5,AR=q(R),A2=q(J),
             B=early(T),BY=q(U) and p[0]<=T<U,BR=early(V),B2=early(P),
             C=q(U) and p[-1]>M,CR=q(U) and p[-1]>N,C2=q(U) and p[-1]>J)
    assert (not z["A"] or z["AJ"]) and (not z["B"] or z["BY"]) and (not z["C"] or z["Q"])
    groups = {}
    def member(k,ok,flag,index):
        if ok:
            groups[k] = (int(flag),index)
    if z["AJ"]:
        member("A_J",True,z["A"],a)
        member("A_N",a<=4 and p[-1]>W,p[a]>W,a)
        member("A_F",a<=4 and p[a]>W,p[-1]>W,a)
    for k,y,h in (("Q","Q",U),("R","AR",R),("2","A2",J)):
        if W!=h and o<=min(W,h) and z["A"]!=z[y] and (k!="2" or J>U):
            member("A_"+k,True,z["A"],a if z["A"] else first(h))
            if k=="Q":
                groups["A_L" if W<U else "A_H"] = groups["A_Q"]
    if z["Q"]:
        r = first(T)
        member("B_Q",True,z["B"],j)
        member("B_T",z["BY"] and j>=3,r<j,j)
        if j>=3:
            h = max(p[1:j-1])
            member("B_I",T<U and h>T,p[0]<=T,j)
            member("B_H",z["B"] and r<=j-2,all(c>T for c in p[r:j-1]),j)
            for k,y,t in (("R","BR",V),("2","B2",P)):
                if p[0]<=min(T,t) and max(T,t)<U:
                    assert (z["B"]!=z[y]) == (min(T,t)<h<=max(T,t))
                    member("B_"+k,z["B"]!=z[y],z["B"],j)
        member("C_Q",M>U,z["C"],j)
        member("C_F",M>U and p[j-1]<=M and j<=4,z["C"],j)
        member("C_L",M>U and j<=4 and max(p[j-1:j+1])<=M,z["C"],j)
        member("C_K",M>U and p[j-1]>M,z["C"],j)
        for k,y,t in (("R","CR",N),("2","C2",J)):
            if min(M,t)>U and M!=t:
                assert (z["C"]!=z[y]) == (min(M,t)<p[-1]<=max(M,t))
                member("C_"+k,z["C"]!=z[y],z["C"],j)
    return z,groups


def coverage(rows,key,years,without=-1):
    g = defaultdict(lambda:[[],[]])
    for d,t,j,v,(z,s) in rows:
        if t!=without and d.year in years and key in s:
            side,h = s[key]
            g[t,d.year,h][side].append((d,t))
    kept = [set(),set()]
    mass = 0
    for item in g.values():
        u=min(map(len,item))
        if u:
            mass+=u
            for i in (0,1):
                kept[i].update(item[i])
    return mass,min(len({d for d,t in x}) for x in kept),min(len({t for d,t in x}) for x in kept)


def certify():
    rows=list(trial())
    for y in range(2015,2022):
        assert Counter(j for d,t,j,v,x in rows if d.year==y)==dict.fromkeys(range(1,18),12)
    result = []
    for key,pair in WITNESS.items():
        for d,t,j,v,(z,s) in rows:
            if j in pair:
                assert s[key]==(int(j==pair[0]),4),(d,t,j,key)
        for years in (set(range(2015,2019)),set(range(2019,2022))):
            m,a,b = coverage(rows,key,years)
            tests = [coverage(rows,key,years-{y}) for y in years]
            symbols = [coverage(rows,key,years,t) for t in range(17)]
            for w,h,n in tests+symbols:
                assert w>0 and h>=20 and n>=5
            result.append((key,min(years),m,a,b,*map(min,zip(*tests)),*map(min,zip(*symbols))))
    diff = [(x,y) for x,y in combinations(CODES,2) if all(z[x]==z[y] for *_,(z,g) in rows)]
    return result,diff


if __name__=="__main__":
    result,diff=certify()
    print("identical",diff)
    for r in result:
        print(*r)
