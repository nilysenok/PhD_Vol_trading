import numpy as np

LIVE="ABCDEFGIJ"


def compute(d,v):
    op,cl=d['hour_o'],d['hour_c']
    result={k:np.zeros(d['c'].shape,bool) for k in ('ok',*LIVE)}
    yes=(np.isfinite(v)&(v>0)&np.isfinite(op)&np.isfinite(cl)&(op>0)&(cl>0)).all(axis=1)
    opened,closed=op.round(12),cl.round(12)
    for j in range(17):
        for i in range(22,len(v)):
            if not (yes[i-2,j] and yes[i-1,j]):
                continue
            idx=np.flatnonzero(yes[i-22:i-2,j])+i-22
            if len(idx)<10:
                continue
            result['ok'][i,j]=True
            center=np.median(v[idx,:,j],axis=0)
            q=v[i-2:i,:,j]
            jump=closed[i-2:i,:,j]>opened[i-2:i,:,j]
            strong=np.round(q/center,9)>1
            weights=q*cl[i-2:i,:,j]
            first=opened[i-2:i,0,j]
            last=closed[i-2:i,-1,j]
            if last[1]>first[1]:
                for k,case in (('A',strong&jump),('G',strong),('D',jump)):
                    result[k][i,j]=case[0].sum()>case[1].sum()
            if last[1]<last[0]:
                total=weights[1].sum()
                result['E'][i,j]=jump[1].sum()<5
                result['I'][i,j]=np.round(weights[1,strong[1]].sum()/total,9)<=.5
                result['B'][i,j]=np.round(weights[1,jump[1]].sum()/total,9)<=.5
            if last[1]<first[1] and last[0]>first[0]:
                late=np.round(weights[:,6:].sum(1)/weights.sum(1),9)
                result['J'][i,j]=late[1]>late[0]
                result['F'][i,j]=last[1]<=first[0] and last[0]<=first[1]
                result['C'][i,j]=result['J'][i,j] and result['F'][i,j]
    return result


def review(d,p,key,s,old,held,fills,trace):
    deny={j for j in p.base if d['peer_'+key][p.day,j] and bool(held[-1,j])==(key in 'BCEFIJ')}
    trace[list(deny)]=1
    return p.base-deny
