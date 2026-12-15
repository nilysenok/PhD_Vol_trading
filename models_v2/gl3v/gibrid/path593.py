"""К596. Exact signs and balances, prior personal close, pre-open only."""
from fractions import Fraction as Q
import numpy as np
from . import pair591 as p

N = p.N
RULES = ('B','R','T','L1','D1','L2','D2','L3','D3')
HYP = RULES[3:]


def path_stats(prices,top,bot):
    # prices are integers in one common unit. Anchor K=top/bot.
    delta = [a*bot-top for a in prices]
    s = [(z>0)-(z<0) for z in delta]
    m = len(prices)-1
    crossings = [j for j in range(1,m+1) if s[j]*s[j-1]<0]
    n = len(crossings)
    balance = Q(0)
    for j in crossings:
        x = abs(delta[j-1])*(prices[j]*bot+top)
        y = abs(delta[j])*(prices[j-1]*bot+top)
        balance += Q(2*min(x,y),x+y)
    occ = Q(-s[0]*sum(s[1:-1]),m-1)
    late = Q(sum(2*j-m-1 for j in crossings),(m-1)*max(n,1))
    return Q(n,m),occ,balance/m,late


def metrics(values,L):
    ratios = [float(v).as_integer_ratio() for v in [L,*values]]
    scale = max(b for a,b in ratios)
    anchor,*path = [a*(scale//b) for a,b in ratios]
    rev = path[::-1]
    out,c = [],[]
    for top,bot in ((anchor,1),(path[0]**2,anchor)):
        left = path_stats(path,top,bot)
        # q_j/K = (p0 pm/K)/p_(m-j). Sign reversal cancels in H1.
        right = path_stats(rev,path[0]*path[-1]*bot,top)
        out.extend([left[0],right[0]])
        out.extend((a+b)/2 for a,b in zip(left[1:],right[1:]))
        c.extend((a-b)/2 for a,b in zip(left[1:],right[1:]))
    return np.array(out+c,float)


def day_features(times,prices,L,broken):
    if broken:
        return 'break',None
    if L is None:
        return 'first',None
    edges = np.r_[0,np.flatnonzero(np.diff(times)!=np.timedelta64(10,'m'))+1,len(times)]
    size = np.diff(edges)
    if size.max()<3:
        return 'short',None
    if size.argmax()!=0:
        return 'late',None
    a = prices[:size[0]]
    m = len(a)-1
    g = np.log(a[0]/L)
    r = np.log(a[1:]/a[:-1])
    logs = np.array([g,np.log(a[-1]/L),r[0]])
    nz = np.flatnonzero(a[1:]!=a[:-1])+1
    clock = (2*int(nz.sum())-len(nz)*(m+1))/((m-1)*max(1,len(nz)))
    return 'ok',np.r_[logs/(1+abs(logs)),float(a[0]==L),m/(m+22),
        (m-len(nz))/m,clock,g*g,(r*r).sum(),abs(g*r[0]),metrics(a,L)]


def features(times,prices,name):
    if not (np.isfinite(prices)&(prices>0)).all() or np.any(times[1:]<=times[:-1]):
        raise ValueError('bars')
    d = times.astype('datetime64[D]')
    dates,begin = np.unique(d,return_index=True)
    data = np.zeros((len(dates),26))
    reasons = []
    for i,(l,r) in enumerate(zip(begin,np.r_[begin[1:],len(d)])):
        broken = name=='IRAO' and np.datetime64('2015-01-20') in dates[max(i-1,0):i+1]
        why,vec = day_features(times[l:r],prices[l:r],prices[l-1] if l else None,broken)
        reasons.append(why)
        if why=='ok':
            data[i] = vec
    return dates,np.asarray(reasons),data


def design(panel,axis,names,paths):
    base = p.query(panel,axis,names)
    x = np.zeros((len(axis),N,23))
    c = np.zeros((len(axis),N,6))
    live = np.zeros((len(axis),N),bool)
    for i,name in enumerate(names):
        days,reasons,f = paths[name]
        stock = panel[panel.ticker.eq(name)]
        if not np.array_equal(days,stock.date.to_numpy('datetime64[D]')):
            raise ValueError('bar calendar')
        j = days.searchsorted(axis)-1
        good = (j>=0)&(reasons[j]=='ok')&(base['t'][:,i]>=0)
        live[:,i] = good
        rows = j[good]
        u = stock.rv.to_numpy(float)[rows]
        b = base['B'][good,i]
        z = f[rows].copy()
        z[:,7:10] /= u[:,None]
        x[good,i] = np.column_stack((np.ones(len(rows)),(u-b)/(u+b),
                                     base['A'][good,i],z[:,:20]))
        c[good,i] = z[:,20:]
    if not np.isfinite(x).all():
        raise ValueError('design')
    return base,x,c,live


def objective(x,r,b):
    f = np.einsum('ij,j->i',x,b)
    y = r*np.exp(-f)
    val = (y+f).sum()/N+11*(b*b).sum()
    grad = np.einsum('ij,i->j',x,1.-y)/N+22*b
    mat = np.einsum('ij,ik,i->jk',x,x,y)/N+22*np.eye(len(b))
    return val,grad,mat


def solve(x,r):
    b = np.zeros(x.shape[1])
    v,g,H = objective(x,r,b)
    for _ in range(60):
        norm = np.linalg.norm(g)
        if norm<1.e-11:
            break
        step = np.linalg.solve(H,g)
        for k in range(48):
            scale = .5**k
            candidate = b-scale*step
            if np.max(abs(np.einsum('ij,j->i',x,candidate)),initial=0.)>500.:
                continue
            u,a,h = objective(x,r,candidate)
            if (u<=v-1.e-4*scale*np.sum(step*g) or
                (u<=v+1.e-13*max(1.,abs(v)) and np.linalg.norm(a)<norm)):
                b,v,g,H = candidate,u,a,h
                break
        else:
            break
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm>1.e-9:
        raise ArithmeticError(norm)
    return b,norm


def predict(frame,axis,names,h,cut,inputs):
    base,x,c,live = inputs
    past = axis<cut
    q = {s:v[past] for s,v in base.items()}
    y,o,tp = p.training(frame,axis[past],names,h,cut,q)
    active = o&live[past]
    facts = y[active]
    out = {'B':base['B'][~past]}
    fit = {}
    params,support = [],[]
    for rule in RULES[1:]:
        parent = 'B'
        if rule=='R':
            mat = x
        elif rule=='T':
            mat = np.concatenate((x,c[:,:,[1,4]]),axis=2)
        else:
            parent = 'T' if rule[-1]=='3' else 'R'
            k = int(rule[-1])-1+3*(rule[0]=='D')
            mat = c[:,:,k:k+1]
        a = mat[past][active]
        z = facts if parent=='B' else facts/fit[parent]
        w,norm = solve(a,z)
        fit[rule] = np.exp(np.einsum('ij,j->i',a,w))
        out[rule] = out[parent]*np.exp(np.einsum('dij,j->di',mat[~past],w))
        params.append(dict(rule=rule,n=active.sum(),last=str(tp[active].max()) if active.any() else '',
                           norm=norm,**{f'b{j}':v for j,v in enumerate(w)}))
        if rule in HYP:
            for i,t in enumerate(names):
                train = active[:,i]
                support.append(dict(rule=rule,ticker=t,n=train.sum(),
                    nz=np.count_nonzero(mat[past,i,0][train]),
                    requested=live[~past,i].sum(),nonzero=np.count_nonzero(mat[~past,i,0]),
                    changed=np.count_nonzero(out[rule][:,i]!=out[parent][:,i])))
            mask = mat[~past,:,0]==0.
            np.testing.assert_array_equal(out[rule][mask],out[parent][mask])
        np.testing.assert_array_equal(out[rule][~live[~past]],out['B'][~live[~past]])
        if not np.isfinite(out[rule]).all() or (out[rule]<=0.).any():
            raise ValueError(rule)
    return out,params,support
