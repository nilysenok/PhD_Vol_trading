"""Independent method: explicit rational intervals for both possible orientations."""
from fractions import Fraction


def compare_to_zero(x):
    return 0 if not x else (1 if x>0 else -1)


def solve(bars):
    rows=[tuple(Fraction.from_float(float(v)) for v in obs) for obs in bars]
    first=rows[:6]
    avg=sum((hi+lo+cl)/3*size for _,hi,lo,cl,size in first)/sum(obs[-1] for obs in first)
    close=[obs[3] for obs in rows]
    meta={"W":float(avg),"trace":f"{avg.numerator}/{avg.denominator}",
          "O":float(rows[0][0]),"O14":float(rows[-1][0])}
    for key in [5,9,13,14]:
        meta["C"+str(key)]=float(close[key])

    def window(index,indices):
        res=[]
        for name,field,extreme in [("H",1,max),("L",2,min),("M",3,max),("m",3,min)]:
            k=name+str(index)
            value=extreme(rows[t][field] for t in indices)
            hits=[t for t in indices if rows[t][field]==value]
            meta[k]=float(value)
            meta[k+"_first"],meta[k+"_last"],meta[k+"_count"]=hits[0],hits[-1],len(hits)
            res.append(value)
        return res
    old_high,old_low,top,bot=window(1,range(6,10))
    high,low,upper,lower=window(2,range(10,14))
    final=close[-1]
    ready=high>low
    passed=ready and final>high
    short=upper-lower<top-bot
    initial=bot<avg<top
    later=lower<avg<upper
    above=upper<top
    below=lower>bot
    inside=above and below
    position=1 if close[13]>(high+low)/2 else 0
    height=1 if final>high+(high-low)/2 else 0
    pattern=[compare_to_zero(z-avg) for z in close[6:14]]
    npos=sum(s>0 for s in pattern[:4])
    balanced=npos==2 and all(pattern[:4])
    transition=close[10]<avg<close[13]
    switched=all(pattern[i]*pattern[i+1]<0 for i in range(3))
    direction=(1 if pattern[0]>0 else 2) if switched else 0
    persistent=min(close[11:13])>avg
    interval=False
    for positive,negative in [((6,8),(7,9)),((7,9),(6,8))]:
        minimum=max(close[i] for i in (*negative,10))
        maximum=min(close[i] for i in (*positive,11,12,13))
        interval |= minimum<avg<maximum
    flags=dict(Q=passed,AS=passed and initial and later and short,
               AU=passed and initial and later and above,AL=passed and initial and later and below,
               AP=passed and inside,A=passed and inside and later,
               BH=passed and old_high==high,BL=passed and old_low<low,
               B=passed and old_low<low and old_high==high,
               CO=passed and switched and transition,
               CH=passed and balanced and close[10]<avg<min(close[11:14]),C=passed and interval)
    return dict(meta,**flags,state="READY" if ready else "FLAT",flat=not ready,
                signs="".join({0:"0",1:"+",-1:"-"}[x] for x in pattern),
                p1=npos,p2=sum(x>0 for x in pattern[4:]),orient=direction,
                shrink_top=compare_to_zero(top-upper),shrink_bottom=compare_to_zero(lower-bot),
                roof=compare_to_zero(high-old_high),floor=compare_to_zero(low-old_low),
                reach=compare_to_zero(old_high-low),close_break=compare_to_zero(final-old_high),
                middle=position,extent=height,cell=(1,2,3,4)[position*2+height] if passed else -1,
                straddle1=initial,straddle2=later,narrower=short,alternating=switched,
                mixed=balanced and transition,run=persistent,hold=balanced and transition and persistent,
                opens_above=rows[14][0]>high)
