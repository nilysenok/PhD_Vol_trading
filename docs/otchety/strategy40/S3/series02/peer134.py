import numpy as np
import peer70


def plan(g):
    return {k:g['k']&g['right'] for k in 'FJGHCBA'}


def execute(g,key,delays,target):
    x = peer70.execute(g['o'],target,g['right'],g['month'],*delays,False)
    w = x['held'].astype(float)
    for j in range(w.shape[1]):
        for i in np.flatnonzero(x['held'][:,j]):
            if x['fills'][i,j]==1:
                begin = i
                price = g['o'][i,j]
                accrued = 0.
                size = 1.
                record,low = -np.inf,np.inf
                age = 0
                sale,opening,pending,level = None,None,None,None
                resolved = False
            w[i,j] = size
            if np.isnan(g['o'][i,j]):
                continue
            if begin<i:
                accrued += np.log1p(g['div'][i,j]/g['o'][i,j])
            if opening is None and sale is not None and i>=sale:
                size,opening = .5,age+1
                paid = np.round(np.log(g['o'][i,j]/price)+accrued-.001,12)
            if pending is not None and i==pending:
                v = i-(2 if i%9 else 1)
                if (g['month'][i]==g['month'][decision] and g['right'][i,j] and
                    target[decision:v+1,j].all() and -1 not in x['orders'][begin:v+1,j]):
                    size = 1
            w[i,j] = size
            age += 1
            value = np.round(np.log(g['c'][i,j]/price)+accrued-(0 if key=='G' else .001),12)
            if value<low:
                low,bottom = value,age
            if sale is None:
                if (age==9 if key=='H' else value<0):
                    sale = i+delays[1]+int(i%9<8)
            elif opening is not None and not resolved:
                trigger = False
                if key=='H':
                    trigger = age==opening+8
                if key in 'AG':
                    trigger = value>max(0.,record)
                if key in 'BJ' and value>=0:
                    resolved = True
                    trigger = key=='J' or bottom>age-bottom
                if key in 'CF':
                    if level is None and value>=-paid:
                        level = i//9
                    if level is not None:
                        trigger = key=='F' or (i%9==8 and i//9>level and
                           not np.isnan(g['o'][i-8:i+1,j]).any() and g['c'][i,j]>g['o'][i-8,j])
                if trigger:
                    resolved = True
                    decision = i
                    pending = i+delays[0]+(i%9<8)
            record = max(record,value)
    return x,w
