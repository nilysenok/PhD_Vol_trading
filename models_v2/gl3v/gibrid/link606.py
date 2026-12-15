"""K609. Marginal-preserving ablation on mature paths."""
import numpy as np
from .bridge605 import inputs,past,midpoint,ref,signal,transition,CHANNELS,state

RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RANCGZE')
TYPES = ('A','N','C','G','B0','B1')


def coupling(month,hit,end):
    n = len(hit)
    h,d = int(hit.sum()),int(end.sum())
    if not n:
        return np.zeros((6,2,2))
    def groups(t):
        j = np.unique(t,return_inverse=True)[1]
        a,b = np.bincount(j,weights=hit),np.bincount(j,weights=end)
        z = np.bincount(j)
        return (np.sum(a*b/z),np.maximum(0.,a+b-z).sum(),np.minimum(a,b).sum())
    null,low,high = groups(month//3)
    c = np.array([np.sum(hit*end),null,groups(month)[0],h*d/n,low,high])
    out = np.stack((n-h-d+c,d-c,h-c,c),axis=1).reshape(6,2,2)
    if np.min(out)<-1.e-12 or not np.allclose(out.sum(axis=1),[n-d,d]):
        raise ValueError('margin')
    return out


def learn(z,hit,x,month,ch):
    end = z>1.
    n = len(z)
    m = np.sqrt(max(n,1))
    tables = np.stack([coupling(month[x==u],hit[x==u],end[x==u]) for u in (0,1)],axis=1)
    nx = np.bincount(x,minlength=2)
    totals = tables[0].sum(axis=0)
    status = ('short' if n<22 else 'end' if totals.sum(axis=0).min()==0 else
              'mid' if totals.sum(axis=1).min()==0 else 'x' if nx.min()==0 else 'ok')
    a = (z[~end].sum()+.5)/(np.sum(~end)+1.)
    b = (z[end].sum()+2.)/(np.sum(end)+1.)
    levels = {}
    records = [dict(x=j,nx=nx[j],n=n,a=a,b=b,status=status) for j in (0,1)]
    for tag,cells in zip(TYPES,tables):
        joint = (cells.sum(axis=0)+.5)/(n+2.)
        q,r,l = transition(joint)
        vals = np.empty(2)
        for t in (0,1):
            u,v,w = transition((cells[t]+m*joint)/(nx[t]+m))
            main = {'F':u*r+(1.-u)*l,'R':q*v+(1.-q)*l,'L':q*r+(1.-q)*w}[ch]
            direct = (tables[0,t,:,1].sum()+m*(totals[:,1].sum()+1.)/(n+2.))/(nx[t]+m)
            if abs(u*v+(1.-u)*w-direct)>1.e-12:
                raise ValueError('direct')
            vals[t] = a+(b-a)*main
            data = (*cells[t].flatten(),q,r,l,u,v,w,vals[t])
            fields = ('n00','n01','n10','n11','q','r','l','qx','rx','lx','f')
            records[t].update({tag+'_'+key:item for key,item in zip(fields,data)})
        levels[tag] = vals
        for record in records:
            record[tag+'_contrast'] = np.log(vals[1]/vals[0])
    f,g = levels['A'],levels['N']
    raw = np.stack((f/g,f,g,f/levels['C'],f/levels['G'],g/f),axis=1)
    freq = (nx+1.)/(n+2.)
    factor = raw/(freq[:,None]*raw).sum(axis=0) if status=='ok' else np.ones_like(raw)
    if not (np.isfinite(factor)&(factor>0.)).all() or np.max(abs((factor*freq[:,None]).sum(axis=0)-1.))>1.e-12:
        raise ValueError('norm')
    for t in (0,1):
        records[t].update(zip('RANCGZ',factor[t]))
    return status,factor,records


def estimate(archive,names,cut):
    who,v,z,k,s,w,y,base,hit = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any() or (w>=v).any() or (s>w).any():
        raise ValueError('immature')
    params,rows = {},[]
    for i,name in enumerate(names):
        ids = (who==i)&(hit>=0)
        last = str(v[ids].max()) if ids.any() else ''
        for ch in CHANNELS:
            status,factor,records = learn(z[ids],hit[ids],signal(k[ids],ch),s[ids].astype('datetime64[M]').astype(int),ch)
            params[i,ch] = (status,factor)
            rows.extend(dict(ticker=name,signal=ch,last=last,**row) for row in records)
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    code = state(x)
    for rule in RULES[2:]:
        c = rule[0]
        j = 'RANCGZ'.index(rule[1]) if rule[1]!='E' else 0
        xs = code[:,:,0 if rule[1]=='E' else 1]
        flag = signal(xs,c)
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
