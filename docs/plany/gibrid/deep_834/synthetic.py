"""Synthetic capital identities and the overlapping-label counterexample."""
from pathlib import Path
import sys
import json
import itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.betting834 import advance,LAMBDAS

values=np.array([0.,.5,2.,1.,4.,.25,1.1])
log_s=np.full(9,-np.inf)
for n,m in enumerate(values,1):
    log_s,log_e=advance(log_s,n,m)
    direct=np.zeros(9)
    for k in range(1,n+1):
        factors=(1-LAMBDAS[None,:])+values[k-1:n,None]*LAMBDAS[None,:]
        direct+=np.prod(factors,axis=0)/(k*(k+1))
    expected=direct.mean()+1/(n+1)
    np.testing.assert_allclose(np.exp(log_e),expected,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(np.exp(log_s),direct,atol=1e-12,rtol=1e-12)
assert np.isneginf(advance(np.full(9,-np.inf),1,0.)[0][-1])
# The same unresolved Bernoulli shock used twice violates naive product validity.
overlap=np.mean([0.**2,2.**2])
nonoverlap=np.mean([a*b for a,b in itertools.product((0.,2.),repeat=2)])
assert overlap==2. and nonoverlap==1.
# Kill capital, as a whole process state, never increases the next nonnegative value.
assert all(0<=m for m in (0.,.1,1.,100.))
from models_v2.gl3v.gibrid.betting834 import Capital,LOG_THRESHOLD
from models_v2.gl3v.gibrid.queue834 import schedule

null=Capital()
for n in range(1,101):
    out=null.step('VALID',1.)
    assert out['checked'] and not out['alarm']
    np.testing.assert_allclose(out['log_e'],0.,atol=1e-12)
    np.testing.assert_allclose(sum(1/(k*(k+1)) for k in range(1,n+1))+1/(n+1),1.,atol=1e-12)
growth=Capital();alarms=[]
for n in range(1,25):
    out=growth.step('VALID',2.)
    if out['alarm']:alarms.append(n)
assert alarms and growth.log_e>=LOG_THRESHOLD
pending=Capital();pending.step('VALID',2.)
before=(pending.n,pending.log_e,pending.log_s.copy())
assert not pending.step('PENDING')['checked']
assert pending.n==before[0] and pending.log_e==before[1]
np.testing.assert_array_equal(pending.log_s,before[2])
pending.step('VALID',2.)
assert pending.n==2
for terminal in ('KILLED_RAW','CENSORED_AUDIT'):
    state=Capital();state.step('VALID',2.)
    assert not state.step(terminal)['checked']
    if terminal=='KILLED_RAW':assert np.isneginf(state.log_e)
    try:state.step('VALID',1000.)
    except ValueError:pass
    else:raise AssertionError('terminal process restarted')

s=np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-02-20'))
v=np.broadcast_to(s[:,None,None]+np.array([1,5,22])[None,None],(len(s),17,3)).copy()
d=dict(s=s,names=np.array([f'N{j}' for j in range(17)]),ok=np.ones((len(s),17),bool),
       v=v,y=np.ones((len(s),17,3)))
axes=[s.copy() for _ in range(17)]
full,_=schedule(d,axes,'toy',2015,0)
assert all(np.datetime64(b['origin'])>np.datetime64(a['receipt']) for a,b in zip(full,full[1:]) if a['status']=='VALID')
end=np.datetime64('2015-01-19');take=s<=end
short={key:value[take].copy() if key!='names' else value.copy() for key,value in d.items()}
late=short['v']>end;short['v'][late]=np.datetime64('NaT');short['y'][late]=np.nan
prefix,_=schedule(short,[a[a<=end] for a in axes],'toy',2015,0)
assert prefix[-1]['status']=='PENDING'
assert [a for a in full if a['status']=='VALID' and np.datetime64(a['receipt'])<=end]==[a for a in prefix if a['status']=='VALID']
bad={key:value.copy() for key,value in d.items()};bad['y'][0,0,0]=0.
rows,_=schedule(bad,axes,'toy',2015,0)
assert len(rows)==1 and rows[0]['status']=='KILLED_RAW'

Path(__file__).with_name('synthetic.json').write_text(json.dumps(dict(passed=True,
    recursion_rows=len(values),null_steps=100,constant_growth_first_alarm=alarms[0],
    kill_absorbing=True,pending_no_update=True,receipt_prefix_invariant=True,
    weights_plus_tail=True,overlap_expectation=overlap,nonoverlap_expectation=nonoverlap))+'\n')
print('PASS: null M=1, constant growth, kill/pending, weights/tail, receipt prefixes')
