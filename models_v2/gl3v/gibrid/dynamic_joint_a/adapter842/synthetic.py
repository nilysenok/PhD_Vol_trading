"""Fake frame/54 metadata/STATE9/prefix tests; actual readers never enabled."""
import numpy as np
import pandas as pd
from .keys import NAMES,START,schedule,native,INVALID_KEY
from .frame import SourceFrame,SourceDomainError
from .prefix import build
from .plan import prepare
from .state import bind,issue,cold_reference
from .readers import source as real_source,native_metadata
from ..parameters import dimension


class Poison:
    def __float__(self):raise AssertionError('FUTURE_RV_DECODED')


class Packet:
    def __init__(self,s):self.s=s;self.reads=[]
    def __getitem__(self,key):
        self.reads.append(key)
        if key=='names':return np.array(NAMES)
        if key=='query_s':return self.s
        raise AssertionError('TARGET_OR_LJ_DECODED:'+key)


def fake():
    civil=np.arange(START,np.datetime64('2019-01-01','D'));days=civil[(civil.astype(int)+3)%7<5]
    return pd.DataFrame([(pd.Timestamp(str(d)),name,1.+.1*np.sin(int(d.astype(int))+i))
        for d in days for i,name in enumerate(NAMES)],columns=['date','ticker','rv'])


def run():
    frame=fake();full=frame[frame.date<=pd.Timestamp('2016-12-31')].copy()
    sources={'full':SourceFrame(full,'2016-12-31'),'T2019':SourceFrame(frame,'2018-12-31')}
    meta={}
    for key,info in schedule().items():
        s=np.arange(info['cut'],info['end']+np.timedelta64(1,'D'))[:30]
        packet=Packet(s);meta[key]=native(packet,key);assert packet.reads==['names','query_s']
    plan=prepare(sources,meta,'c'*64,'d'*64)
    assert len(plan.scopes)==18 and len(plan.deliveries)==54 and len(plan.prefixes)==13 and plan.passed
    prefix=build(sources['full'],np.datetime64('2015-01-01'),'c'*64,'d'*64)
    assert prefix.status=='READY' and prefix.all17_Ni22
    try:plan.prefixes['changed']=prefix
    except TypeError:pass
    else:raise AssertionError('mutable prefix cache')
    low=full[(full.ticker.isin(NAMES[:9]))|(full.groupby('ticker').cumcount()<10)]
    partial=build(SourceFrame(low,'2016-12-31'),np.datetime64('2015-01-01'),'c'*64,'d'*64)
    assert partial.status=='READY' and partial.active.sum()==9 and not partial.all17_Ni22
    assert (partial.counts[9:]==10).all() and np.isfinite(partial.location).all()
    future=full.copy();future['rv']=future.rv.astype(object);future.loc[future.date>=pd.Timestamp('2015-01-01'),'rv']=Poison()
    poisoned=build(SourceFrame(future,'2016-12-31'),np.datetime64('2015-01-01'),'c'*64,'d'*64)
    assert poisoned.cache_key==prefix.cache_key
    # The known corrupt positive mark retains its KEY, but not a likelihood row.
    january=build(sources['full'],np.datetime64('2015-02-01'),'c'*64,'d'*64)
    mark=next(r for r in january.records if (r.day,r.index)==INVALID_KEY)
    assert mark.status=='KNOWN_IRAO_INVALID'
    assert january.prepared.key_count==sum(january.key_counts.ravel())
    assert january.prepared.observation_count==january.prepared.key_count-1
    bad=full.copy();mask=(bad.ticker=='IRAO')&(bad.date==pd.Timestamp('2015-01-20'));bad.loc[mask,'rv']=0.
    broken=build(SourceFrame(bad,'2016-12-31'),np.datetime64('2015-02-01'),'c'*64,'d'*64)
    assert broken.status=='SOURCE_DOMAIN_FAILURE' and any(r.status=='ZERO_DOMAIN_FAILURE' for r in broken.records)
    try:bind(broken)
    except SourceDomainError:pass
    else:raise AssertionError('bad source fitted')
    theta=np.zeros(dimension(17));model=bind(prefix,theta,theta,fit_passed=True)
    axes=np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-01-07'))
    result=issue(model,sources['full'],axes,np.datetime64('2015-12-31'))
    assert len(result['s'])==6 and result['mean'].shape==(6,2,18)
    # Altering current/future marks cannot change an earlier issued state.
    altered=full.copy();altered.loc[altered.date>=pd.Timestamp('2015-01-05'),'rv']=1e10
    earlier=issue(model,SourceFrame(altered,'2016-12-31'),axes[:5],np.datetime64('2015-12-31'))
    np.testing.assert_array_equal(result['mean'][:5],earlier['mean'])
    extra=pd.DataFrame([(pd.Timestamp('2015-01-03'),NAMES[0],10.)],columns=['date','ticker','rv'])
    now=issue(model,SourceFrame(pd.concat([full,extra],ignore_index=True),'2016-12-31'),axes[:3],np.datetime64('2015-12-31'))
    np.testing.assert_array_equal(result['mean'][:3],now['mean'])
    broken_past=full.copy();broken_past.loc[0,'rv']=2.
    try:issue(model,SourceFrame(broken_past,'2016-12-31'),axes[:1],np.datetime64('2015-12-31'))
    except ValueError as e:assert str(e)=='842_CHANGED_FIT_PREFIX'
    else:raise AssertionError('stale prefix accepted')
    cold=build(SourceFrame(full[full.ticker!=NAMES[-1]],'2016-12-31'),np.datetime64('2015-01-01'),'c'*64,'d'*64)
    assert cold.status=='COLD_NO_FIT'
    cm=bind(cold,Poison(),Poison());calls=[];n=meta['full_2015Q1_1']
    parent=lambda key,fields:(calls.append((key,fields)) or np.ones((len(n.s),17)))
    fallback=cold_reference(cm,n,parent);assert len(calls)==1 and not fallback['fitted']
    try:cold_reference(model,n,parent)
    except ValueError:pass
    else:raise AssertionError('active fit loaded LJ')
    for callback,args in [(real_source,('2016-12-31',)),(native_metadata,('full_2015Q1_1',))]:
        try:callback(*args)
        except PermissionError:pass
        else:raise AssertionError('actual reader enabled')
    print('PASS:18 scopes/54 metadata/13 prefix proofs, KEY/IRAO/zero, clock/cold, STATE9 poison, no real reads')


if __name__=='__main__':run()
