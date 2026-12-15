"""Synthetic-compatible parameter and training-key export, no archive loader."""
from fractions import Fraction as F
import hashlib
from numeric import canonical, enclosure, exact, mp, evaluate, real, PRECISIONS, upper_pass
from real import mean,total,ivmax,NumericalStop
from model import fit_coarse

def residual(matrix,beta,rhs,precision):
    mp.iv.dps=precision;cache={};out=[]
    for row,y in zip(matrix,rhs):
        terms=[evaluate(real(a)*real(b),cache) for a,b in zip(row,beta)]
        yy=evaluate(real(y),cache)
        num=abs(sum(terms,mp.iv.mpf(0))-yy)
        den=ivmax(mp.iv.mpf(1),abs(yy)+sum((abs(t) for t in terms),mp.iv.mpf(0)))
        from numeric import interval
        out.append(interval(num/den))
    if not all(upper_pass(v) for v in out):raise NumericalStop('model equation residual')
    return out

def coarse(rows):
    n=len(rows);distinct=len({r['target'] for r in rows})
    common={'n':n,'distinct':distinct,'cold':distinct<22,'precision':None,
            'cold_reason':'insufficient_distinct' if distinct<22 else None}
    if distinct<22:
        return dict(common,**{k:None for k in ('M','rhs','center','beta','qbar','residual')}),None
    fit=fit_coarse(rows)
    center=[real(1)]+fit['center'];beta=[real(0)]+fit['beta']
    matrix=[[real(22*int(i==j)) if i==0 or j==0 else fit['matrix'][i-1][j-1] for j in range(7)] for i in range(7)]
    rhs=[real(0)]+fit['rhs']
    for p in PRECISIONS:
        try:
            r=residual(matrix,beta,rhs,p);cache={}
            enc=lambda x:enclosure(x,p,cache)
            common.update(precision=p,M=[[enc(v) for v in row] for row in matrix],
                          rhs=list(map(enc,rhs)),center=list(map(enc,center)),
                          beta=list(map(enc,beta)),qbar=enc(fit['qbar']),residual=r)
            return common,fit
        except NumericalStop:pass
    raise NumericalStop('coarse export unresolved')

def loading(rows,channel):
    n=len(rows);distinct=len({r['target'] for r in rows})
    common={'n':n,'distinct':distinct,'ready':distinct>=22,'precision':None,
            'cold_reason':None if distinct>=22 else 'insufficient_distinct' if n else 'empty_training'}
    if not n:
        common.update({k:None for k in ('center_T','center_YminusMu','numerator','denominator','beta','residual')})
        common['effective_beta']=exact(0)
        return common,real(0)
    t=[real(r[channel]) for r in rows];y=[real(r['Y'])-real(r['mu_old']) for r in rows]
    tc,yc=mean(t),mean(y)
    num=total((x-tc)*(z-yc) for x,z in zip(t,y));den=22+total((x-tc)*(x-tc) for x in t)
    beta=num/den
    for p in PRECISIONS:
        try:
            rr=residual([[den]],[beta],[num],p)[0];cache={}
            enc=lambda x:enclosure(x,p,cache)
            common.update(precision=p,center_T=enc(tc),center_YminusMu=enc(yc),
                          numerator=enc(num),denominator=enc(den),beta=enc(beta),
                          effective_beta=enc(beta),residual=rr)
            return common,beta
        except NumericalStop:pass
    raise NumericalStop('loading export unresolved')

def training(rows,cut,require_T=False):
    keys=[]
    for r in rows:
        assert r['block_cut']<=r['s']<r['block_stop']
        assert r['block_cut']<=r['v']<r['block_stop']
        assert r['v']<cut and r['received']<=cut and r['valid']
        if require_T:assert r['T_ready']
        keys.append([r['branch'],r['source_block'],r['s'],r['ticker'],r['target_idx'],r['v'],r['received']])
    hashed=lambda v:hashlib.sha256(b''.join(canonical(x) for x in v)).hexdigest()
    extrema={}
    for k,j,f in [('min_s',2,min),('max_s',2,max),('min_v',5,min),('max_v',5,max),('max_received',6,max)]:
        extrema[k]=f(x[j] for x in keys) if keys else None
    return dict(extrema,n=len(keys),distinct=len({x[4] for x in keys}),
                common_keys_sha256=hashed(sorted(keys)),original_order_sha256=hashed(keys),
                status='available' if keys else 'empty_training',reason=None if keys else 'empty_training')

def prediction(B,features,fit):
    """Ideal coarse price before its single saved RN64 conversion."""
    from real import maximum
    if fit is None or not fit['ready']:return real(B)
    q=fit['qbar']+total((x-c)*b for x,c,b in zip(features[1:],fit['center'],fit['beta']))
    return real(B)*maximum(0,q)
