import numpy as np

LIVE="ABCDEFGIJ"


def compute(money):
    result=np.full((len(money),10,17),-1,dtype=int)
    for j in range(17):
        prices=money[:,:,j]
        complete=prices.min(1)>=0
        for t in range(20,len(prices)):
            block=prices[t-20:t][complete[t-20:t]]
            n=len(block)
            if n<10:
                continue
            ordered=np.sort(block,axis=0)
            result[t,:9,j]=ordered[n//2]+ordered[(n-1)//2]
            pooled=np.sort(block.flatten())
            result[t,9,j]=pooled[len(pooled)//2]+pooled[(len(pooled)-1)//2]
    return result


def review(d,p,key,s,old,held,fills,why):
    today=set(p.base)
    history=s.setdefault('history',{})
    for j in list(history):
        if j not in today or j not in p.prev:
            del history[j]
    for j in p.prev&today:
        for h,x in enumerate(fills[-9:,j]):
            if x>0:
                history[j]=None
            elif x<0 and j in history:
                history[j]=h
    scope={j for j in p.base if not held[-1,j] and d['k'][p.day-1,j]}
    norms=d['other346'][p.day]
    group=set()
    if key in 'CFJ' and (len(scope)<2 or any(norms[2,j]<0 for j in scope)):
        return today
    for j in scope:
        local,overall=norms[2,j],norms[-1,j]
        if local<0:
            continue
        if key in 'ADG':
            if j in history:
                continue
            block=local<overall if key=='G' else (overall if key=='D' else local)<2*100*10**6
        elif key in 'BEI':
            if history.get(j) is None:
                continue
            threshold=norms[history[j],j] if key!='I' else 2*100*10**6
            block=(overall if key=='E' else local)<threshold
        else:
            block=(overall if key=='F' else local)<2*100*10**6
        if block:
            group.add(j)
    if group and key in 'CF':
        group=scope
    for j in group:
        why[j]=1
    return today-group
