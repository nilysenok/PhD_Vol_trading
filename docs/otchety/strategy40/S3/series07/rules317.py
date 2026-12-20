import numpy as np

LIVE = "ABCDEFGIJ"


def positive(d,key,t):
    m=d['metals'][t]
    if not m[0]:
        return None
    if key=='C':
        return (m[10:14]>0).sum()>=3
    if key=='J':
        return m[5]>0
    group=d['fresh'][t-2:t].all(0)
    if group.sum()<9:
        return None
    moves=(d['c'][t-1,group]/d['c'][t-2,group]).round(12)
    return 2*(moves>1).sum()>len(moves)


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    left,right=d['metals'][i-1:i+1]
    if key in 'CFJ':
        paid=(s.get('paid',False)|(fills[-9:]>0).any(0))&p.base&p.prev
        s['paid']=paid
        pause=s.get('pause',np.zeros(17,bool))&p.base
        up=positive(d,key,i)
        if up:
            pause[:]=False
        elif up is not None and positive(d,key,i-1):
            pause |= paid&~held[-1]
        s['pause']=pause
        trace[pause]=1
        return p.base&~pause
    group=d['fresh'][i-3:i].all(0)
    if group.sum()<9 or not right[0]:
        return p.base.copy()
    price=d['c'][i-3:i,group]
    prev,now=(price[1:]/price[:-1]).round(12)
    if key in 'ADG':
        if not left[0]:
            return p.base.copy()
        local=(prev>np.median(prev))&(now<np.median(now))
        x,y=np.round(np.median(d['metals'][i-1:i+1,14:].round(10),axis=1),10)
        allow={'A':x>0>y,'D':True,'G':left[5]>0>right[5]}[key]
        remove=local&allow
    else:
        market=2*(now<1).sum()>len(now)
        save={'B':(right[10:14]<0).sum()>=3,'E':True,'I':right[5]<0}[key]
        remove=market&~((now>1)&save)
    block=np.zeros(17,bool)
    block[group]=remove
    block &= held[-1]&p.base
    trace[block]=1
    return p.base&~block
