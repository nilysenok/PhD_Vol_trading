"""K573. Personal and pooled estimates on the K572 design."""
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np

from . import function570 as fun, local569 as prev, krug564_566 as runner
from .local569 import COLUMNS,W,X,T,OK
from .spread569 import FEATURES,prepare
from .krug564_566 import ROOT,EXTRA,day,warmup,execute,normalize
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True


def preflight():
    runner.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_local569.py',
                    'tests/gl3v_gibrid/test_function570.py'],check=True)


def profile(g,k,w,z,level):
    r = g.y.to_numpy()/(g.B.to_numpy()*level)
    fits = {}
    base,params = normalize(g[runner.fields(k,'V',prev)].to_numpy())
    for label in ('P','V','T'):
        if label=='V' and k==22:
            fits[k,label] = None,np.array([]),0.,0.
            continue
        if k==5:
            a,p = normalize(g[runner.fields(k,label,prev)].to_numpy())
            vt,beta,err = fun.output_fit(a,r)
            identified = label=='V' or fun.proj(a[:,:-1],a[:,-1])[-1]
            fits[k,label] = (p,vt,identified),beta,err,0.
            continue
        name = T[k] if label=='T' else X[k]
        x,ps = normalize(g[[name]].to_numpy())
        vt,a,q,identified = fun.proj(base,x[:,0])
        carry = None
        delta,err = 0.,0.
        if identified:
            if k==63 and label!='V':
                carry = q,r
            else:
                delta,err,_ = fun.local(q,r)
        info = (params,ps,vt,identified,q.min(),q.max(),carry)
        fits[k,label] = info,np.r_[a,delta],err,0.
    return fits


def join(params):
    for tag in ('P','T'):
        key = 63,tag
        active = {t:s[3] for t,(_,s) in params.items() if s and key in s[3]}
        data = {t:fits[key][0][-1] for t,fits in active.items() if fits[key][0][-1] is not None}
        prior,solutions = fun.pooled(data)
        for t,fits in active.items():
            info,beta,_,_ = fits[key]
            beta[-1],error,_ = solutions.get(t,(0.,0.,0.))
            fits[key] = info[:-1]+(None,),beta,error,prior
    return params


def sign(s,k):
    info,beta,_,_ = s[3][k,'P']
    b = beta[-1] if k!=5 or info[-1] else 0.
    return b,0 if abs(b)<=1.e-12 else int(np.sign(b))


def forecast(g,s,k,label):
    info,beta,_,_ = s[3][k,label]
    f = g.B.to_numpy()*(s[0]+s[1])
    if info is None:
        return f,0,0.
    if k==5:
        pars,vt,_ = info
        w = normalize(g[runner.fields(k,label,prev)].to_numpy(),pars)[0]
        shift = fun.mv(w,beta)
    else:
        pars,ps,vt,active,lo,hi,_ = info
        if not active:
            return f,0,0.
        w = normalize(g[runner.fields(k,'V',prev)].to_numpy(),pars)[0]
        x = normalize(g[[T[k] if label=='T' else X[k]]].to_numpy(),ps)[0][:,0]
        shift = beta[-1]*np.clip(x-fun.mv(w,beta[:-1]),lo,hi)
    shift[fun.unsupported(w,vt)] = 0.
    if not np.isfinite(shift).all():
        raise ArithmeticError('forecast')
    return f*np.exp(np.clip(shift,-1.,1.)),int((abs(shift)>=1.).sum()),max(abs(shift))


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(570,check or all_cuts,570)
    preflight()
    if all_cuts:
        decision = ROOT/'early_570/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_570').mkdir(exist_ok=True)
        day.save(ROOT/'deep_570/COEF.csv',runner.coefficients(True,570,trained).to_csv(index=False),check)
    else:
        runner.early(check,570,trained,prepare,SPEC)
