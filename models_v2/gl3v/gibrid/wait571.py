"""K574. Identical estimator and fallback on three different waiting-time signals."""
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import function570 as fun, cross571 as mark, krug564_566 as runner
from .cross571 import COLUMNS,W,X,T,OK
from .krug564_566 import ROOT,EXTRA,day,warmup,execute,normalize,mass,KEY
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
FEATURES = [*mass.FEATURES,*COLUMNS]


def preflight():
    from .krug570_572 import preflight as prior
    prior()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_cross571.py'],check=True)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    refs = pd.read_csv(mass.audit.OUT/'sources.csv').set_index(['end','ticker'])
    bars = {t:mass.audit.read(t,end) for t in x.ticker.unique()}
    if any(mass.audit.digest(b)!=refs.loc[(end,t),'sha256'] for t,b in bars.items()):
        raise ValueError('A558 changed')
    prev = runner.lag(x[KEY+['rv']],bars,mark)
    x = x.join(prev,validate='one_to_one')
    if not np.isfinite(x.loc[x.B.notna(),COLUMNS]).all(axis=None):
        raise ValueError('incomplete lag')
    z = z.merge(x[KEY+COLUMNS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def profile(g,k,w,z,level):
    r = g.y.to_numpy()/(g.B.to_numpy()*level)
    fits = {(k,'V'):(None,np.array([]),0.,0.)}
    base,params = normalize(g[runner.fields(k,'V',mark)].to_numpy())
    for label,name in [('P',X[k]),('T',T[k])]:
        x,ps = normalize(g[[name]].to_numpy())
        vt,a,q,identified = fun.proj(base,x[:,0])
        delta,err,_ = fun.local(q,r) if identified else (0.,0.,0.)
        info = params,ps,vt,identified,q.min(),q.max()
        fits[k,label] = info,np.r_[a,delta],err,0.
    return fits


def sign(s,k):
    b = s[3][k,'P'][1][-1]
    return b,0 if abs(b)<=1.e-12 else int(np.sign(b))


def forecast(g,s,k,label):
    info,beta,_,_ = s[3][k,label]
    f = g.B.to_numpy()*(s[0]+s[1])
    if info is None or not info[3]:
        return f,0,0.
    pars,ps,vt,_,lo,hi = info
    w = normalize(g[runner.fields(k,'V',mark)].to_numpy(),pars)[0]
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
    guard(570,check or all_cuts,571)
    preflight()
    if all_cuts:
        decision = ROOT/'early_571/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_571').mkdir(exist_ok=True)
        day.save(ROOT/'deep_571/COEF.csv',runner.coefficients(True,571,trained).to_csv(index=False),check)
    else:
        runner.early(check,571,trained,prepare,SPEC)
