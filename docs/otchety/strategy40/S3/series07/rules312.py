import numpy as np

LIVE = "ABCDEFGIJ"


def frame(d,t):
    a = d['c'][t-2].round(12)
    b = d['hour_o'][t-1,0].round(12)
    c = d['c'][t-1].round(12)
    ok = d['fresh'][t-2:t].all(0) & np.isfinite(b) & (b>0)
    return a,b,c,ok


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    s['paid']=(s.get('paid',False)|(fills[-9:]>0).any(0))&p.prev&p.base
    a,b,c,valid = frame(d,i)
    news = d['fx'][i,0]==1
    up = news and d['fx'][i,1]>0
    if key in 'ADG':
        condition = valid & ~held[-1]
        local = (b>a)&(c<=a)
        foreign = up
    elif key in 'BEI':
        condition = valid & held[-1] & (b<a)
        local = c<a
        if key=='B':
            condition &= news
        foreign = news and d['fx'][i,1]>=0
    else:
        u,v,w,seen = frame(d,i-1)
        condition = valid & seen & s['paid'] & ~held[-1]
        local = (b>a)&(c<=b)&(v>u)&(w<=v)
        foreign = up and d['fx'][i-1,0]==1 and d['fx'][i-1,1]>0
    if key in 'DEF':
        cause = local
    elif key in 'GIJ':
        cause = foreign
    elif key=='B':
        cause = local | foreign
    else:
        cause = local & foreign
    block = condition & p.base & cause
    trace[block]=1
    return p.base & ~block
