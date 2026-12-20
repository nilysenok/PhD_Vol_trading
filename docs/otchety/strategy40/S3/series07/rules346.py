import numpy as np

LIVE="ABCDEFGIJ"
SIZE=200_000_000


def compute(money):
    out=np.full((len(money),10,17),-1,dtype=np.int64)
    complete=(money>=0).all(1)
    if len(money)<21:
        return out
    y=np.lib.stride_tricks.sliding_window_view(complete,20,axis=0)
    i,j=np.where(y[:-1].sum(-1)>=10)
    if len(i):
        days=i[:,None]+np.arange(20)
        block=money[days,:,j[:,None]]
        good=complete[days,j[:,None]]
        data=np.where(good[:,:,None],block,np.nan)
        out[i+20,:9,j]=np.nanmedian(data,axis=1)*2
        out[i+20,9,j]=np.nanmedian(data,axis=(1,2))*2
    return out


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    paid=s.setdefault('paid',np.zeros(17,bool))
    sale=s.setdefault('sale',np.full(17,-1,int))
    for h in range(9):
        x=fills[-9+h]
        paid[x>0]=True
        sale[x>0]=-1
        sale[(x<0)&paid]=h
    current=p.base&p.prev
    paid[~current]=False
    sale[~current]=-1
    quotes=d['hourly346'][i]
    hour,all_hours=quotes[2],quotes[9]
    ready=p.base&~held[-1]&d['k'][i-1]
    eligible=ready&(hour>=0)
    if key in 'ADG':
        thin={'A':hour<SIZE,'D':all_hours<SIZE,'G':hour<all_hours}[key]
        deny=eligible&~paid&thin
    elif key in 'BEI':
        exit_hour=quotes[sale,np.arange(17)]
        thin={'B':hour<exit_hour,'E':all_hours<exit_hour,'I':hour<SIZE}[key]
        deny=eligible&(sale>=0)&thin
    else:
        if ready.sum()<2 or not (ready==eligible).all():
            return team
        scarce=(all_hours if key=='F' else hour)<SIZE
        deny=eligible&(scarce if key=='J' else (eligible&scarce).any())
    trace[deny]=1
    return team&~deny
