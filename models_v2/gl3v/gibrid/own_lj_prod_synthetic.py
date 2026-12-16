"""Pure production-scaffold contracts. No actual source or final candidate."""
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import own_lj_core as old
from .own_lj_prod_state import AnnualState,strict_prefix
from .own_lj_prod_bank import TeacherBank,digest
from .own_lj_prod_model import FrozenLJ
from .own_lj_prod_driver import schedule,run_backbone


def main():
    from .own_lj_prod_semantic import main as semantic
    semantic()
    rng=np.random.default_rng(5912026)
    names=tuple(sorted(['IRAO']+[f'N{i:02}' for i in range(16)]))
    dates=pd.bdate_range('2014-06-02',periods=1050)
    frame=pd.DataFrame([dict(ticker=name,date=d,rv=.001*np.exp(.1*i+.2*np.sin(k/13)),jump=.00001)
                        for i,name in enumerate(names) for k,d in enumerate(dates)])
    cut=np.datetime64('2015-01-01')
    state=AnnualState(strict_prefix(frame,cut),names,cut)
    fixed=state.parameters.copy()
    for s in np.array(['2015-01-05','2015-02-02','2015-03-30'],dtype='datetime64[D]'):
        prefix=strict_prefix(frame,s)
        xp=state.advance(prefix,s)
        ref=old.xp_kernel.features(old.state.trajectory(prefix,list(names),cut),np.array([s]))[1]
        np.testing.assert_allclose(xp,ref,rtol=1e-12,atol=1e-15)
        np.testing.assert_array_equal(state.parameters,fixed)
    before=state.state.copy()
    try:state.advance(frame,np.datetime64('2015-04-01'))
    except ValueError:pass
    else:raise AssertionError('future raw view accepted')
    np.testing.assert_array_equal(before,state.state)
    newcut=np.datetime64('2015-04-01')
    fresh=AnnualState(strict_prefix(frame,newcut),names,newcut)
    assert fresh.cut==newcut and fresh is not state
    bank=TeacherBank('full',names)
    model=FrozenLJ('full',strict_prefix(frame,cut),bank,cut)
    issued=model.issue(strict_prefix(frame,'2015-03-20'),'2015-03-20','2015Q1')
    keys=[bank.record(a) for a in issued]
    checksums=[digest(bank.issues[k][0]) for k in keys]
    t0=issued[0]['T0'].copy()
    receipts={}
    for h,v in [(1,'2015-03-23'),(5,'2015-03-27')]:
        receipts[h,'2015-03-20']=dict(Y=np.full((1,17),.002),
            v=np.full((1,17),np.datetime64(v)),received_at=np.full((1,17),np.datetime64(v)))
    bank.close_quarter('2015Q1',receipts,np.datetime64('2015-04-01'))
    assert not bank.history16[22] and not bank.history19[22]
    np.testing.assert_allclose(bank.history19[1][0][4],(.002/t0).ravel(),rtol=1e-14)
    assert checksums==[digest(bank.issues[k][0]) for k in keys]
    try:bank.close_quarter('2015Q1',{},np.datetime64('2015-07-01'))
    except ValueError:pass
    else:raise AssertionError('late cross-quarter settlement reopened bank')
    try:FrozenLJ('T2019',strict_prefix(frame,newcut),bank,newcut)
    except ValueError:pass
    else:raise AssertionError('branch history mixing')
    # Active frozen fits must equal the proved batch kernels on artificial data.
    rich=TeacherBank('full',names)
    s=np.repeat(np.arange(np.datetime64('2014-11-01'),np.datetime64('2014-12-01')),17)
    i=np.tile(np.arange(17),30);v=s+np.timedelta64(1,'D')
    z16=rng.uniform(-.5,.5,(len(s),16));z19=rng.uniform(-.5,.5,(len(s),19))
    rho=np.exp(rng.normal(0,.1,(len(s),4)))
    for h in old.H:
        rich.history16[h]=[(s,v,i,z16,rho)]
        rich.history19[h]=[(s,v,i,z19,rho[:,0])]
    fitted=FrozenLJ('full',strict_prefix(frame,cut),rich,cut)
    out=fitted.issue(strict_prefix(frame,'2015-01-05'),'2015-01-05','2015Q1')
    for h,a in zip(old.H,out):
        _,rows,r16=old.level.eligible(rich.history16[h],cut)
        expected16=old.level.apply(r16,rows,a['z16'],a['ready16'],a['B'],a['XP'],list(names))[0]
        for name in ('O','R','T0'):np.testing.assert_allclose(a[name],expected16[name],rtol=1e-13,atol=1e-15)
        _,rows,r19=old.contrast.eligible(rich.history19[h],cut)
        expected19=old.contrast.apply(r19,rows,a['z19'],a['ready19'],a['T0'],list(names))[0]
        np.testing.assert_allclose(a['L_J'],expected19['L_J'],rtol=1e-13,atol=1e-15)
    assert schedule('full')[4:6]==[('2016','validation'),('2017','outer')]
    assert schedule('T2019')[-2:]==[('2018','validation'),('2019','outer')]
    # Small provider proves driver event order without a real source or learner.
    seen=[]
    class SyntheticProvider:
        def past(self,s):return strict_prefix(frame,s)
        def origins(self,q):
            period=pd.Period(q)
            return dates[(dates>=period.start_time)&(dates<=period.end_time)][3:4].to_numpy('datetime64[D]')
        def receipts(self,q,requests,receipt_cut):
            assert all((r['h'],r['origin']) in seen for r in requests)
            panel=self.past(receipt_cut);result={}
            for request in requests:
                y,v=old.p.labels(panel,np.array([request['origin']],dtype='datetime64[D]'),list(names),request['h'])
                result[request['key']]=dict(Y=y,v=v,received_at=v.copy())
            return result
    def sink(a,phase):seen.append((int(a['h']),str(a['s'][0])))
    replay,journal=run_backbone('full',names,SyntheticProvider(),sink,schedule('full')[:6])
    assert len(seen)==36 and len(replay.closed)==12 and len(journal)==6
    assert journal[-1]['block']=='2017' and journal[-1]['model_cut']=='2017-01-01'
    assert replay.history16[1] and replay.history19[1]
    from . import own_lj_prod_gate as gate
    with patch.object(gate.importlib,'import_module',side_effect=AssertionError('source import')):
        try:gate.run_registered()
        except ValueError:pass
        else:raise AssertionError('semantic gate admitted unqualified final')
    print('PASS own-LJ production pure scaffold: online/state replay, frozen fits,')
    print('  immutable quarterly teachers, cross-quarter discard, branch isolation, guard-first')


if __name__=='__main__':main()
