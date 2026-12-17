"""Own head certificates/minima and issuance algebra; no readers."""
from decimal import Decimal
from math import fsum
import mpmath as mp
import numpy as np
from . import head_reference as ref
from .process_compare import same,features


def geometry(arrays):
    i,s,x=[arrays['train_'+k] for k in ('i','s','x')]
    count=np.bincount(i,minlength=17);active=np.flatnonzero(count>=22)
    same(active,arrays['active']);specs={}
    if len(active)<9:choice='COLD_LJ';take=np.empty(0,int)
    else:
        specs={r:ref.design(i,s,x,r) for r in ('C','H','S')}
        rank=ref.rank(*(specs[r] for r in ('C','H','S')))
        same(rank['ranks'],arrays['rank'])
        assert np.isfinite(rank['reference']) and rank['reference']>0
        choice='FULL' if rank['passed'] else 'C_ONLY';take=specs['C']['take']
    assert choice==str(arrays['head_policy'])
    if len(take):assert (arrays['train_v'][take,2]<arrays['cut']).all()
    return choice,specs,take


def certificate(spec,ratio,strings,stored):
    assert strings.dtype.kind=='U' and strings.ndim==1
    decimal=[Decimal(str(v)) for v in strings]
    for value,text in zip(decimal,strings):
        assert value.is_finite() and len(value.as_tuple().digits)<=40 and format(value,'E')==text
    with mp.workdps(55):
        beta=[mp.mpf(str(v)) for v in decimal]
        gradient=ref.mp_gradient(spec['x'],ratio,spec['weights'],spec['pen'],beta)
        inf=max(abs(v) for v in gradient);norm=mp.sqrt(mp.fsum(v*v for v in gradient))
        assert inf<=mp.mpf('1e-11')
        penalty=mp.fsum(mp.mpf(float(p))*b*b/2 for p,b in zip(spec['pen'],beta))
        delta=penalty;offset=mp.mpf('0')
        for row,y,w in zip(spec['x'],ratio,spec['weights']):
            eta=mp.fsum(mp.mpf(float(x))*b for x,b in zip(row,beta))
            yy,ww=mp.mpf(float(y)),mp.mpf(float(w))
            delta+=ww*(yy*mp.expm1(-eta)+eta);offset+=ww*yy
        expected=np.array([float(delta+offset),float(delta),float(penalty),float(inf),float(norm)])
    same(stored[:5],expected)
    assert np.isfinite(stored).all() and (stored[5:]>=0).all() and np.equal(stored[5:],np.floor(stored[5:])).all()
    return float(inf)


def fit_and_check(arrays,output,ratio):
    choice,specs,take=geometry(arrays)
    same(take,output['fit_take']);assert str(output['parameter_source'])==choice
    rules=() if choice=='COLD_LJ' else ('C',) if choice=='C_ONLY' else ('C','H','S')
    params={};max_error=0.;max_gradient=0.
    expected_columns=('raw','delta','penalty','gradient_inf','gradient_l2','iterations','backtracks','overflow_trials')
    assert tuple(output['certificate_columns'])==expected_columns
    for rule in ('C','H','S'):
        assert bool(output['fitted_'+rule])==(rule in rules)
        assert int(output[rule+'_beta_decimal_precision'])==40
        strings,cert=output[rule+'_beta_decimal'],output[rule+'_certificate']
        if rule not in rules:
            assert strings.size==cert.size==0
            assert rule+'_design' not in output
            continue
        spec=specs[rule]
        for a,b in (('design','x'),('weights','weights'),('pen','pen')):same(output[rule+'_'+a],spec[b])
        assert len(strings)==spec['x'].shape[1] and cert.shape==(8,)
        max_gradient=max(max_gradient,certificate(spec,ratio,strings,cert))
        own=np.array(ref.solve(spec['x'],ratio,spec['weights'],spec['pen']),float)
        exported=np.array([float(Decimal(str(v))) for v in strings])
        error=float(abs(own-exported).max());assert error<=1e-11;max_error=max(max_error,error)
        m=len(spec['ids']);private=np.zeros(17)
        for row,name in enumerate(spec['ids']):private[name]=fsum(spec['helmert'][row]*own[:m-1])
        shared=own[m-1:];same(output[rule+'_private'],private);same(output[rule+'_shared'],shared)
        params[rule]=(private,shared)
    return choice,params,len(rules),max_error,max_gradient


def issue(choice,parameters,anchor,x,ready):
    shape=anchor.shape;f=np.repeat(anchor[None,:,:],4,axis=0);eta=np.zeros_like(f)
    if choice=='COLD_LJ':return f,eta
    rules=('C',) if choice=='C_ONLY' else ('C','H','S')
    for k,rule in enumerate(rules):
        private,shared=parameters[rule];width={'C':1,'H':2,'S':3}[rule]
        for t,i in zip(*np.nonzero(ready)):
            eta[k,t,i]=private[i]+shared[0]+fsum(shared[1:]*x[t,i,:width])
            f[k,t,i]*=np.exp(min(.5,max(-.5,eta[k,t,i])))
            if rule=='S':
                eta[3,t,i]=private[i]+shared[0]+fsum(shared[1:3]*x[t,i,:2])
                f[3,t,i]*=np.exp(min(.5,max(-.5,eta[3,t,i])))
    if choice=='C_ONLY':f[1:]=f[0];eta[1:]=eta[0]
    return f,eta


def support(arrays,forecast):
    counts=np.zeros((17,3),int)
    for i in arrays['active']:
        ready=arrays['query_ready'][:,i]
        counts[i]=[sum(ready),sum(abs(np.log(forecast[2,ready,i]/forecast[1,ready,i]))>1e-12),
            sum(abs(np.log(forecast[2,ready,i]/forecast[3,ready,i]))>1e-12)]
    return counts,bool(sum((counts[arrays['active']]>=22).all(axis=1))>=9)
