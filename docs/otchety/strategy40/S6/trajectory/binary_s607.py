"""Author: integer comparisons on a common power-of-two grid."""
from math import gcd


def scale(seq):
    parts=[float(x).as_integer_ratio() for x in seq]
    base=max(d for n,d in parts)
    return [n*(base//d) for n,d in parts],base


def cmp(x,y):
    return int(x>y)-int(x<y)


def solve(bars):
    prices,unit=scale(x for row in bars for x in row[:4])
    o,h,l,c=[prices[i::4] for i in range(4)]
    v,_=scale(row[4] for row in bars[:6])
    w=sum(v[i]*(h[i]+l[i]+c[i]) for i in range(6))
    d=3*sum(v)
    g=gcd(w,d*unit)
    ans=dict(trace=str(w//g)+"/"+str(d*unit//g),W=w/(d*unit),O=o[0]/unit,
             O14=o[14]/unit,**{f"C{i}":c[i]/unit for i in (5,9,13,14)})
    levels={}
    for j,start in enumerate((6,10),1):
        for label,series,func in (("H",h,max),("L",l,min),("M",c,max),("m",c,min)):
            key=label+str(j)
            seq=series[start:start+4]
            value=levels[key]=func(seq)
            ans[key]=value/unit
            ans[key+"_first"]=start+seq.index(value)
            ans[key+"_last"]=start+3-seq[::-1].index(value)
            ans[key+"_count"]=seq.count(value)
    roof,floor=levels["H2"],levels["L2"]
    flat=roof==floor
    q=not flat and c[14]>roof
    a=levels["M1"]-levels["M2"]
    b=levels["m2"]-levels["m1"]
    s1=levels["m1"]*d<w<levels["M1"]*d
    s2=levels["m2"]*d<w<levels["M2"]*d
    s=q and s1 and s2
    bh=q and roof==levels["H1"]
    bl=q and floor>levels["L1"]
    signs="".join("0+-"[cmp(x*d,w)] for x in c[6:14])
    early,late=signs[:4],signs[4:]
    orient=1 if early=="+-+-" else 2 if early=="-+-+" else 0
    f=early.count("+")==early.count("-")==2 and late[0]=="-" and late[-1]=="+"
    j=late[1:3]=="++"
    co=q and f and bool(orient)
    ch=q and f and j
    middle=int(2*c[13]>roof+floor)
    extent=int(2*(c[14]-roof)>roof-floor)
    ans.update(flat=flat,state="FLAT" if flat else "READY",Q=q,AS=s and a+b>0,
               AU=s and a>0,AL=s and b>0,AP=q and a>0 and b>0,A=s and a>0 and b>0,
               BH=bh,BL=bl,B=bh and bl,CO=co,CH=ch,C=co and ch,
               signs=signs,p1=early.count("+"),p2=late.count("+"),orient=orient,
               shrink_top=cmp(a,0),shrink_bottom=cmp(b,0),roof=cmp(roof,levels["H1"]),
               floor=cmp(floor,levels["L1"]),reach=cmp(levels["H1"],floor),
               close_break=cmp(c[14],levels["H1"]),middle=middle,extent=extent,
               cell=1+2*middle+extent if q else -1,straddle1=s1,straddle2=s2,
               narrower=a+b>0,alternating=bool(orient),mixed=f,run=j,hold=f and j,
               opens_above=o[14]>roof)
    return ans
