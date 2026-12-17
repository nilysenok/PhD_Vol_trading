"""Independent fake-only DYN842 adapter checks. No actual source or model fit."""
import math
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842 import frame,keys,prefix


class Poison:
    def __float__(self):raise AssertionError('forbidden current/future/value field read')
    def __array__(self,*args,**kwargs):raise AssertionError('forbidden array decode')


class Packet(dict):
    def __getitem__(self,key):
        if key not in ('names','query_s'):raise AssertionError('Y/v/LJ metadata read')
        return super().__getitem__(key)


def reader_toys(readers,table,schedule):
    from unittest.mock import patch
    key=next(iter(schedule));info=schedule[key];base=readers.REPO
    c=dict(qualified_reader_lock_path='fake_lock',qualified_reader_lock_sha256='1'*64,
           code_chain_sha256={'fake_direct':'2'*64},source_metadata='fake_csv',source_metadata_sha256='3'*64,
           source_path='/fake/raw',source_file_sha256='4'*64,lineage_path='fake_lineage',lineage_sha256='5'*64)
    digest={str(base/'fake_lock'):'1'*64,str(base/'fake_direct'):'2'*64,str(base/'fake_csv'):'3'*64,
            '/fake/raw':'4'*64,str(base/'fake_transitive'):'6'*64,str(base/'fake_lineage'):'5'*64}
    def text(path,*args,**kwargs):
        if path==readers.HERE/'SOURCE_CONTRACT.json':return json.dumps(c)
        if path==base/'fake_lock':return json.dumps(dict(files={'fake_transitive':'6'*64}))
        raise AssertionError('unexpected metadata file')
    calls=[];seen=[]
    def opaque(path):seen.append(str(path));return digest[str(path)]
    def qualified(end):
        assert end=='2016-12-31' and set(digest)-{str(base/'fake_lineage')}<=set(seen)
        calls.append(end);return table
    modules={'models_v2.gl3v.gibrid.screen591':SimpleNamespace(source=qualified),
             'models_v2.gl3v.gibrid.krug39_41_core':SimpleNamespace(PRICE=Path('/fake/raw'))}
    with patch.object(Path,'read_text',text),patch.object(readers,'opaque',opaque),patch.dict(sys.modules,modules):
        readers.source('2016-12-31',root_read_allowed=True);assert calls==['2016-12-31']
        calls.clear()
        with patch.object(modules['models_v2.gl3v.gibrid.krug39_41_core'],'PRICE',Path('/fake/other')):
            try:readers.source('2016-12-31',root_read_allowed=True)
            except ValueError as error:assert str(error)=='842_RESOLVED_PRICE_PATH_CHANGED'
            else:raise AssertionError('changed resolver path accepted')
        assert not calls
        for bad in ('fake_transitive','fake_direct','fake_csv','/fake/raw'):
            calls.clear();target=str(base/bad) if not bad.startswith('/') else bad
            with patch.object(readers,'opaque',side_effect=lambda path: '0'*64 if str(path)==target else digest[str(path)]):
                try:readers.source('2016-12-31',root_read_allowed=True)
                except ValueError:pass
                else:raise AssertionError('changed source/code binding accepted')
            assert not calls


def source_fixture(cut='2015-02-01'):
    dates=pd.date_range('2014-01-01','2015-02-06',freq='B')
    rows=[]
    for date in dates:
        for i,name in enumerate(keys.NAMES):
            value=math.exp(i/17+date.day/100)
            if date<pd.Timestamp(keys.START) or date>=pd.Timestamp(cut):value=Poison()
            rows.append((date,name,value,Poison(),Poison(),Poison()))
    return pd.DataFrame(rows,columns=['date','ticker','rv','Y','v','LJ'])


def build(table,cut=np.datetime64('2015-02-01')):
    return prefix.build(frame.SourceFrame(table,'2016-12-31'),cut,'a'*64,'b'*64)


def run():
    table=source_fixture();cut=np.datetime64('2015-02-01')
    result=build(table,cut)
    assert result.status=='READY' and result.active.all()
    expected=table[(table.date>=pd.Timestamp(keys.START))&(table.date<pd.Timestamp(cut))]
    for i,name in enumerate(keys.NAMES):
        rows=expected[expected.ticker==name]
        valid=rows[~((rows.date==pd.Timestamp('2015-01-20'))&(name=='IRAO'))]
        assert result.counts[i]==len(valid)
        np.testing.assert_allclose(result.location[i],sum(math.log(float(v)) for v in valid.rv)/len(valid),atol=2e-15,rtol=2e-15)
        for w in range(7):
            assert result.key_counts[i,w]==sum(rows.date.dt.dayofweek==w)
            assert result.pi[i,w]==(1. if w<5 else 0.)
    assert result.start==int(keys.START.astype(int))
    assert sum(result.civil_counts)==int(cut.astype('datetime64[D]').astype(int))-result.start
    irao=next(r for r in result.records if (r.day,r.index)==keys.INVALID_KEY)
    assert irao.status=='KNOWN_IRAO_INVALID'
    assert dict(result.prepared.typed_counts)['INVALID']==1
    # Cache contains actual qualified past, not later values or row ordering.
    other=table.iloc[::-1].reset_index(drop=True).copy()
    other.loc[other.date>=pd.Timestamp(cut),'rv']='unread opaque future'
    assert build(other,cut).cache_key==result.cache_key
    changed=table.copy();at=(changed.date==pd.Timestamp(keys.START))&(changed.ticker==keys.NAMES[0])
    changed.loc[at,'rv']=2.
    assert build(changed,cut).cache_key!=result.cache_key
    for values in (result.counts,result.active,result.location,result.pi,result.key_counts,result.civil_counts):
        assert not values.flags.writeable
    # New zero/nonfinite/negative rows retain KEY but explicitly fail the domain.
    for invalid in (0.,-1.,float('nan')):
        for date,name in ((pd.Timestamp(keys.START),keys.NAMES[0]),(pd.Timestamp('2015-01-20'),'IRAO')):
            bad=table.copy();bad.loc[(bad.date==date)&(bad.ticker==name),'rv']=invalid
            failure=build(bad,cut)
            assert failure.status=='SOURCE_DOMAIN_FAILURE'
            assert failure.key_counts.sum()==result.key_counts.sum()
    # Nine Ni>=22 and all17 own locations; no forced pooled location.
    days=pd.date_range(keys.START,pd.Timestamp(keys.START)+pd.Timedelta(days=40),freq='B')
    rows=[(d,name,math.exp(i/17)) for i,name in enumerate(keys.NAMES)
          for d in (days if i<9 else days[:1])]
    small=pd.DataFrame(rows,columns=['date','ticker','rv'])
    ready=build(small,np.datetime64('2014-07-21'))
    assert ready.active.sum()==9 and ready.status=='READY' and not ready.all17_Ni22
    np.testing.assert_allclose(ready.location,np.arange(17)/17,atol=2e-15,rtol=2e-15)
    cold=build(small[~((small.ticker==keys.NAMES[8])&(small.date>days[0]))],np.datetime64('2014-07-21'))
    assert cold.active.sum()==8 and cold.status=='COLD_NO_FIT'
    missing=build(small[small.ticker!=keys.NAMES[-1]],np.datetime64('2014-07-21'))
    assert missing.status=='COLD_NO_FIT' and np.isnan(missing.location[-1])
    # Native projection reads exactly names/query_s; all54 keys retain h/cut scope.
    schedule=keys.schedule();assert len(schedule)==54
    branch_cuts=set();calendar_cuts=set()
    for key,info in schedule.items():
        packet=Packet(names=keys.NAMES,query_s=np.array([info['cut'],info['end']]),Y=Poison(),v=Poison(),LJ=Poison())
        meta=keys.native(packet,key)
        assert meta.h==info['h'] and not meta.s.flags.writeable
        branch_cuts.add((meta.tag,meta.block));calendar_cuts.add(meta.cut)
    assert len(branch_cuts)==18 and len(calendar_cuts)==13
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842 import plan
    class CalendarSource:
        def __init__(self,end):self.endpoint=keys.day(np.datetime64(end))
        def marks(self,d,strict=False):
            assert d<=self.endpoint
            if (d+3)%7>=5:return ()
            return tuple(frame.Mark(d,i,'KNOWN_IRAO_INVALID' if (d,i)==keys.INVALID_KEY else 'POSITIVE',
                                    math.exp(i/17+(d%11)/100)) for i in range(17))
    natives={k:keys.native(Packet(names=keys.NAMES,query_s=np.arange(info['cut'],info['cut']+22)),k)
             for k,info in schedule.items()}
    planned=plan.prepare({tag:CalendarSource(end) for tag,end in keys.ENDS.items()},natives,'a'*64,'b'*64)
    assert planned.passed and not planned.source_domain_failure
    assert len(planned.prefixes)==13 and len(planned.scopes)==18 and len(planned.deliveries)==54
    try:planned.prefixes['mutation']=None
    except TypeError:pass
    else:raise AssertionError('mutable prefix cache')
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842 import state,readers
    # Fake fixed parameters, never an optimizer or actual model artifact.
    theta=np.zeros(222);model=state.bind(result,theta,theta,fit_passed=True)
    issue=state.issue(model,frame.SourceFrame(table,'2016-12-31'),
                      np.array(['2015-02-01','2015-02-02'],dtype='datetime64[D]'),np.datetime64('2015-02-06'))
    assert len(issue['s'])==2 and issue['mean'].shape==(2,2,18)
    assert not issue['native_presence_filtered']
    assert issue['receipt_audit'][-1]['last_processed']=='2015-02-01'
    try:state.issue(model,frame.SourceFrame(changed,'2016-12-31'),np.array([cut]),np.datetime64('2015-02-06'))
    except ValueError as error:assert str(error)=='842_CHANGED_FIT_PREFIX'
    else:raise AssertionError('mutated past prefix accepted')
    # Monday zero is current and unread on Monday; it stops Tuesday delivery.
    zero=table.copy();zero.loc[zero.date==pd.Timestamp('2015-02-02'),'rv']=0.
    source=frame.SourceFrame(zero,'2016-12-31')
    try:state.issue(model,source,np.array(['2015-02-03'],dtype='datetime64[D]'),np.datetime64('2015-02-06'))
    except frame.SourceDomainError as error:assert len(error.marks)==17
    else:raise AssertionError('closed zero mark silently accepted')
    # Default deny happens before any file/code/source hashing or decoder.
    from unittest.mock import patch
    with patch.object(readers,'opaque',side_effect=AssertionError('actual path read')):
        for action in (lambda:readers.source('2016-12-31'),lambda:readers.native_metadata(next(iter(schedule)))):
            try:action()
            except PermissionError:pass
            else:raise AssertionError('default source permission accepted')
    reader_toys(readers,table,schedule)
    return dict(passed=True,fake_only=True,actual_source_reads=0,model_fits=0,
                native_keys=54,branch_cuts=18,calendar_cuts=13)


if __name__=='__main__':print(run())
