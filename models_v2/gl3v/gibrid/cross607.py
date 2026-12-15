"""K610. Donor and recipient must share origin, midpoint and target."""
import numpy as np
from .bridge605 import inputs,past,midpoint,ref,signal,transition,state

CHANNELS = 'IMB'
FEATURE = dict(I='F',M='R',B='L')
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RAPQCDZE')
TYPES = 'APQCV'


def peers(study):
    who,v,z,k,s,w,y,base,hit = study
    ends = z>1.
    output = np.zeros((len(who),5),dtype=int)
    ids = np.flatnonzero(hit>=0)
    dates = np.stack((s,w,v),axis=1)
    _,g = np.unique(dates[ids],axis=0,return_inverse=True)
    mask = 1<<who[ids]
    values = np.stack((mask,np.ones_like(g),hit[ids],ends[ids],hit[ids]*ends[ids]),axis=1)
    for j in range(values.shape[1]):
        total = np.bincount(g,weights=values[:,j]).astype(int)
        output[ids,j] = total[g]-values[:,j]
    if np.any(output[:,0]&(1<<who)):
        raise ValueError('self')
    return output


def joint(h,d,donors):
    _,n,a,b,c = donors.T
    if np.any(n<12):
        raise ValueError('support')
    h1,d1 = a/n,b/n
    add = (a*b-c)/(n*(n-1))
    first = np.stack([h,h1,h,h1,h1])
    last = np.stack([d,d,d1,d1,d1])
    both = np.stack([h*d,h1*d,h*d1,c/n,add])
    diff = both[0]-both[1]-both[2]+both[3]
    np.testing.assert_allclose(diff,(n*h*d-a*d-b*h+c)/n,atol=1.e-14)
    out = np.stack((1.-first-last+both,last-both,first-both,both),axis=-1)
    if np.any(out < -1.e-14) or np.any(abs(out.sum(axis=-1)-1.)>1.e-14):
        raise ValueError('probability')
    return out.reshape(5,len(n),2,2)


def learn(z,hit,x,donors,ch):
    end = z>1.
    n = len(z)
    m = np.sqrt(max(n,1))
    joint_rows = joint(hit,end.astype(int),donors)
    tables = np.stack([joint_rows[:,x==u].sum(axis=1) for u in (0,1)],axis=1)
    nx = np.bincount(x,minlength=2)
    totals = tables[0].sum(axis=0)
    status = ('short' if n<22 else 'end' if totals.sum(axis=0).min()==0 else
              'mid' if totals.sum(axis=1).min()==0 else 'x' if nx.min()==0 else 'ok')
    a = (z[~end].sum()+.5)/(np.sum(~end)+1.)
    b = (z[end].sum()+2.)/(np.sum(end)+1.)
    levels = {}
    records = [dict(x=j,nx=nx[j],n=n,a=a,b=b,status=status) for j in (0,1)]
    for tag,cells in zip(TYPES,tables):
        q,r,l = transition((cells.sum(axis=0)+.5)/(n+2.))
        vals = np.empty(2)
        for t in (0,1):
            u,v,w = transition((cells[t]+m*(cells.sum(axis=0)+.5)/(n+2.))/(nx[t]+m))
            main = {'I':q*v+(1.-q)*l,'M':u*r+(1.-u)*l,'B':q*r+(1.-q)*w}[ch]
            vals[t] = a+(b-a)*main
            data = (*cells[t].flatten(),q,r,l,u,v,w,vals[t])
            fields = ('n00','n01','n10','n11','q','r','l','qx','rx','lx','f')
            records[t].update({tag+'_'+key:item for key,item in zip(fields,data)})
        levels[tag] = vals
        for record in records:
            record[tag+'_contrast'] = np.log(vals[1]/vals[0])
    A,P,Q,C,V = (levels[key] for key in TYPES)
    def contrast(t):
        return {'I':A*t/(P*Q),'M':P/t,'B':Q/t}[ch]
    R = contrast(C)
    raw = np.stack((R,A,P,Q,C,contrast(V),1./R),axis=1)
    freq = (nx+1.)/(n+2.)
    factor = raw/(freq[:,None]*raw).sum(axis=0) if status=='ok' else np.ones_like(raw)
    if not (np.isfinite(factor)&(factor>0.)).all() or np.max(abs((factor*freq[:,None]).sum(axis=0)-1.))>1.e-12:
        raise ValueError('norm')
    for t in (0,1):
        records[t].update(zip('RAPQCDZ',factor[t]))
    return status,factor,records


def estimate(archive,names,cut):
    who,v,z,k,s,w,y,base,hit,counts = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any() or (w>=v).any() or (s>w).any():
        raise ValueError('immature')
    params,rows = {},[]
    for i,name in enumerate(names):
        ids = (who==i)&(hit>=0)&(counts[:,1]>=12)
        last = str(v[ids].max()) if ids.any() else ''
        for ch in CHANNELS:
            status,factor,records = learn(z[ids],hit[ids],signal(k[ids],FEATURE[ch]),counts[ids],ch)
            params[i,ch] = (status,factor)
            rows.extend(dict(ticker=name,signal=ch,last=last,**row) for row in records)
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    code = state(x)
    for rule in RULES[2:]:
        c = rule[0]
        j = 'RAPQCDZ'.index(rule[1]) if rule[1]!='E' else 0
        xs = code[:,:,0 if rule[1]=='E' else 1]
        flag = signal(xs,FEATURE[c])
        level = xp.copy()
        for i,name in enumerate(names):
            status,weights = params[i,c]
            use = xs[:,i]>=0
            level[use,i] *= weights[flag[use,i],j]
            changed = np.sum(abs(level[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(rule=rule,ticker=name,status=status,missing_x=(~use).sum(),
                               active=use.sum() if status=='ok' else 0,different=changed))
        z[rule] = level
    return z,counts
