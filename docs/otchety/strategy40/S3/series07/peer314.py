import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    y,x=d['metals'][i-1],d['metals'][i]
    names=set(p.base)
    rates={j:np.round(d['c'][i-1,j]/d['c'][i-2,j],12)
           for j in range(17) if d['fresh'][i-2,j] and d['fresh'][i-1,j]}
    if not x[0] or len(rates)<9:
        return names
    prices=sorted(rates.values())
    mid=(prices[(len(prices)-1)//2]+prices[len(prices)//2])/2
    def higher(row,index,sign=1):
        return sum(row[j]==sign for j in range(index,index+4))
    if key=='A':
        block=higher(x,6)>2 and higher(x,10,-1)>2
    elif key=='D':
        block=x[5]==1
    elif key=='G':
        block=higher(x,6)>2
    elif key=='I':
        block=min(x[6:10])<=0
    elif key=='E':
        block=x[5]!=-1
    elif key=='B':
        block=x[5]!=-1 or min(x[10:14])<=0
    elif not y[0]:
        block=False
    elif key=='F':
        block=y[5]>0>=x[5]
    else:
        k=10 if key=='C' else 6
        block=higher(y,k)>2>=higher(x,k)
    if block:
        for j in p.base & set(rates):
            if key in 'ADG':
                hit=not held[-1,j] and rates[j]<=mid
            elif key in 'BEI':
                hit=held[-1,j] and rates[j]<1
            else:
                hit=1<rates[j]<mid
            if hit:
                trace[j]=1
                names.remove(j)
    return names
