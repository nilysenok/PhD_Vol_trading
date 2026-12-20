import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    now=p.day
    t=now-1
    a,b,_,w=d['schedule'][now]
    hot=a and (b if key not in 'GIJ' else w==4 and not b)
    def quote(i,j,h=8):
        value=np.round(d['hour_c'][i,h,j],12)
        return value if np.isfinite(value) and value>0 else None
    def exceeds(j):
        values={}
        for col in range(17):
            left=quote(t-1,col)
            right=quote(t,col)
            if left and right:
                values[col]=np.round(right/left,12)
        return len(values)>=9 and j in values and values[j]>max(1,np.median(list(values.values())))
    def ready(j,start):
        if held[-1,j]:
            return False
        if key in 'DEF':
            return True
        if key in 'BI':
            return exceeds(j)
        last=quote(t,j)
        if key in 'AG':
            return last is not None and last>=quote(start-1,j)
        mark=quote(start,j,3)
        return mark is None or (last is not None and mark<last)
    paused={}
    for j in p.base:
        if j in s:
            if not ready(j,s[j]):
                paused[j]=s[j]
        elif hot:
            owned=bool(held[-1,j])
            if key in 'ADG':
                op=np.round(d['hour_o'][t,0,j],12)
                c=quote(t,j)
                stop=owned and c is not None and np.isfinite(op) and c<op
            else:
                stop=(not owned) if key in 'BEI' else owned
            if stop:
                paused[j]=now
    s.clear()
    s.update(paused)
    for j in s:
        trace[j]=1
    return p.base-set(s)
