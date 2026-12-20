import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    result=set(p.base)
    new=key in ('A','D','G')
    close=d['c']
    purchases=np.where(fills>0)
    for j in sorted(p.base):
        if held[-1,j]==new or not d['k'][i-1,j]:
            continue
        mark=i-11 if new else max(purchases[0][purchases[1]==j])//9-1
        if not 5<=mark<=i-6:
            continue
        def safe(a,b):
            q=close[a:b]
            return set(np.flatnonzero((np.isfinite(q)&(q>0)&d['fresh'][a:b]).all(axis=0)))
        sample=safe(mark-5,mark+1)
        if len(sample)<9 or not sample.issubset(safe(i-11,i)):
            continue
        level=(close[mark,list(sorted(sample))]/close[mark-5,list(sorted(sample))]).round(12)
        ix=sorted(zip(level,sorted(sample)),key=lambda y:-y[0])
        um=len(sample)//3
        high={u for _,u in ix[:um]}
        low={u for _,u in ix[-um:]}
        middle=sample-high-low
        if new:
            if j not in low or not all(close[i-1,j]>q for q in close[i-11:i-1,j]):
                continue
            up={u for u in middle if close[i-6,u]>close[i-11,u]}
            back={u for u in up if close[i-1,u]<=close[i-11,u]}
            majority=len(up)>len(middle-up)
            cut={'A':majority and len(back)>len(up-back),'D':majority,'G':True}[key]
        elif j in high:
            def records(end):
                return set(np.flatnonzero((close[end]>close[end-5:end]).all(0)))&sample
            prev,now=records(i-6),records(i-1)
            def more(ids):
                return len(now&ids)>len(ids-now)
            if key in ('B','I','E'):
                which=low if key=='B' else sample
                second=more(which) and len(prev&which)<len(now&which)
                cut=j in prev-now and (key=='I' or not second)
            else:
                top=len(prev&high)>len(high-prev)
                cut=not more(low) and {'C':top and more(middle),'J':True,'F':top}[key]
        else:
            continue
        if cut:
            result.remove(j)
            trace[j]=1
    return result
