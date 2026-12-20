import numpy as np


def signals(l,c,k,right):
    a,b,d = np.zeros((3,len(c)),bool)
    prior = False
    age = 100
    for t,on in enumerate(k):
        growth = t>=17 and min(l[t-8:t+1])>min(l[t-17:t-8])
        if not on or not right[t]:
            age = 100
        elif growth and not prior:
            age = 0
        else:
            age += 1
        prior = growth
        if not on:
            continue
        d[t] = age<9 and growth
        if t==0 or not k[t-1]:
            a[t] = b[t] = True
            limit,high,price = l[t],c[t],c[t]
        else:
            a[t] = a[t-1] and growth
            if c[t]>high:
                high = c[t]
                if l[t]>limit:
                    price,limit = c[t],l[t]
            b[t] = b[t-1] and not (c[t]<limit and np.log(c[t]/price)<0)
    return dict(A=a,B=b,C=d)
