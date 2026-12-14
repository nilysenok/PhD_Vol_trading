"""Independent exact ratios, real delayed books and saved-only C118 proof."""
from pathlib import Path
from fractions import Fraction
import sys,json,copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c118_independent_pipeline as OWN
import c118_pipeline as AUTHOR
import c118_independent_source as M
from c116_independent_execution import simulate
from c118_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return value


def tables(role,market,name='C118:S5-1',**options):
    return role.central_result(market,name,**options)['views']['primary']['tables']


def day():return pd.bdate_range('2015-01-05',periods=9)[1]


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_all_six_native_sources_delayed_own_books(market,strategy,mechanism):
    name=f'C118:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
    assert len(b['events'])>0 and b['ledger'].x.eq(1).sum()>0 and b['ledger'].x.eq(0).sum()>0
    for key in ('crossings','evening','events','decisions','orders','ledger'):
        pd.testing.assert_frame_equal(a[key].reset_index(drop=True),b[key].reset_index(drop=True),check_dtype=False)
    assert b['decisions'].selected.dtype==bool
    assert b['ledger'].loc[b['ledger'].x==1,'timestamp'].dt.strftime('%H:%M').eq('18:20').all()
    assert b['positions'].loc[b['positions'].vremya.dt.year<2015,'position'].eq(0).all()


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',(-1,0,1))
def test_k_neighbours(market,role,offset):
    b=tables(role,market,offset=offset)
    assert b['events'].source_id.str.endswith('|'+str(offset)).all() and len(b['ledger'])>0


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',(True,0.,2,-2,'0'))
def test_k_schema(market,role,offset):
    with pytest.raises(ValueError):tables(role,market,offset=offset)


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('gap_v0','div','expired','pending'))
def test_delayed_fill_guards(market,role,kind):
    value=changed(market);stamp=day()+pd.Timedelta(minutes=1100);b=value['bary']['AFLT']
    if kind=='gap_v0':b.loc[b.vremya==stamp,['open','high','low','close','volume']]=[50.,51.,49.,50.,0.]
    elif kind=='div':b.loc[b.vremya==stamp,'zapret_div']=True
    else:
        value['bary']['AFLT']=b.loc[~((b.vremya.dt.normalize()==day()) & (b.vremya.dt.hour*60+b.vremya.dt.minute>=1100))]
        if kind=='pending':
            value['bary']={t:f.loc[f.vremya<stamp] for t,f in value['bary'].items()}
            value['dni']=pd.DatetimeIndex(sorted({s for f in value['bary'].values() for s in f.vremya.dt.normalize()}))
    out=tables(role,value);r=out['orders'].loc[out['orders'].ticker=='AFLT'].iloc[0]
    assert r.status==('filled' if kind=='gap_v0' else kind)
    if kind=='gap_v0':assert out['ledger'].iloc[0].price==50.
    elif kind=='div':assert r.open_bar>=0 and not len(out['ledger'].loc[(out['ledger'].ticker=='AFLT')&(out['ledger'].timestamp==stamp)])
    else:assert r.open_bar==-1


@pytest.mark.parametrize('role',ROLES)
def test_future_edits_and_permutation_preserve_past(market,role):
    value=changed(market)
    for b in value['bary'].values():b.loc[b.vremya.dt.year>=2021,'volume']*=2
    value['bary']=dict(reversed(list(value['bary'].items())))
    a=tables(role,market);b=tables(role,value)
    cutoff=value['bary']['AFLT'].index[value['bary']['AFLT'].vremya.dt.year>=2021][0]
    for k in ('crossings','events','decisions','orders'):
        clean=lambda f:f.loc[f.bar<cutoff].sort_values(['ticker','bar']).reset_index(drop=True)
        pd.testing.assert_frame_equal(clean(a[k]),clean(b[k]),check_dtype=False)


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c118_generated import markets,synthetic_provenance
    from c118_reproduce import operations
    from c118_stage import run_stage
    from c118_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c118_both_'+str(cash))
    full,standard,original,_=markets(cash=cash);descriptors=operations();outputs={}
    for role,module in (('author',AUTHOR),('independent',OWN)):
        outputs[role]=out/role
        result=run_stage(outputs[role],module.callbacks(full,standard,original,descriptors),
            synthetic_provenance(full),role=role,scorer=module.score_result)
        for name in OWN.CENTRES:
            metrics=result[name]['primary'];assert len(metrics['years'])==7
            if cash:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    comparison=compare_saved(outputs['author'],outputs['independent'])
    assert comparison['money_views']==14 and comparison['position_arrays']==238
    return outputs,comparison,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive
    assert compared['money_views']==14 and compared['position_arrays']==238
    print('C118_BOTH_CASH_PASS' if cash else 'C118_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C118:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','crossings','evening','orders','events','decisions','ledger'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c118_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('A','B','F','z','bars','direction','level','event_clock','decision_time','order_status','open_bar','fee'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c118_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent']
    view=json.loads(primary(root).read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:
        assert items['events'].empty
        return
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    row=items['evening'].index[items['evening'].stats!=''][0]
    if which in ('A','B','F','z','bars'):
        stats=json.loads(items['evening'].loc[row,'stats'])
        if which in ('A','B','F'):stats[which]=str(Fraction(stats[which])+1)
        elif which=='z':stats['z'][0]=(float.fromhex(stats['z'][0])+1.).hex()
        else:stats['bars']=stats['bars'][1:]
        items['evening'].loc[row,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif which=='direction':items['crossings'].loc[0,'direction']*=-1
    elif which=='level':items['crossings'].loc[0,'level']+=1.
    elif which=='event_clock':items['events'].loc[0,'signal_time']+=pd.Timedelta(minutes=1)
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='order_status':items['orders'].loc[0,'status']='div'
    elif which=='open_bar':items['orders'].loc[0,'open_bar']+=1
    else:items['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(items,view['metadata'],raw,'C118:S5-1')


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c118_saved import verify_artifacts
    import c118_sides,c116_orders,c118_independent_source,c116_independent_execution
    import c107_independent_book,c104_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(AUTHOR,'evaluate'),(AUTHOR,'execution'),(OWN,'central_result'),(OWN,'execute'),
        (c118_sides,'crossings'),(c118_sides,'statistic'),(c118_sides,'evaluate'),
        (OWN,'crossings'),(OWN,'evening'),(OWN,'assemble'),(AUTHOR,'assemble'),
        (c118_independent_source,'crossings'),(c118_independent_source,'evening'),(c118_independent_source,'statistics'),
        (c116_independent_execution,'simulate'),(c116_orders,'execution'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c118_stage import guarded
    from c118_store import RunStore
    from c118_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=day()+pd.Timedelta(minutes=1100)
    b.loc[b.vremya==start,'high']=np.nan
    name='C118:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'crossings','evening','orders','events','decisions','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()



def witnesses(prices,volumes,directions,levels):
    return pd.DataFrame(dict(bar=np.arange(len(prices)),typical=prices,weight=volumes,direction=directions,level=levels))


@pytest.mark.parametrize('volumes',((.1,.2,.3),(1.,2.,3.),(2.**-1000,1.,2.**900)))
def test_exact_signed_sums_and_frozen_next_event(volumes):
    from c118_sides import statistic
    rows=witnesses([20.,10.,30.],volumes,[1,-1,1],[18.,12.,25.]);v=list(map(Fraction.from_float,volumes))
    own=M.statistics(rows,26.)
    assert Fraction(own['A'])==v[0]-v[1]+v[2]
    assert Fraction(own['B'])==sum(v)
    assert Fraction(own['F'])==-v[0]+v[1]-v[2]
    assert own['z']==[10..hex(),30..hex(),26..hex()]
    for i,k in enumerate(('A','B','F'),1):
        text,accepted=statistic(list(rows.itertuples()),26.,i)
        assert json.loads(text)==own and accepted==(Fraction(own[k])>0)


def test_event_sign_not_multiplied_twice_and_single_terminal_typical():
    rows=witnesses([9.],[.1],[-1],[8.]);r=M.statistics(rows,10.)
    assert Fraction(r['A'])<0 and Fraction(r['B'])>0 and Fraction(r['F'])>0
    r=M.statistics(rows,9.);assert r['F']=='0'
    rows=witnesses([10.,20.],[1.,1.],[1,-1],[15.,15.]);r=M.statistics(rows,15.)
    assert r['A']==r['B']==r['F']=='0'


def test_removing_internal_event_relinks_and_exact_roundtrip():
    rows=witnesses([10.,30.,20.],[2.**-1000,1.,2.**-1000],[1,-1,1],[9.,31.,19.])
    a=M.statistics(rows,25.);b=M.statistics(rows.drop(index=1),25.)
    assert a['z']==[30..hex(),20..hex(),25..hex()] and b['z']==[20..hex(),25..hex()]
    assert a['F']!=b['F'] and Fraction(b['A']).denominator.bit_length()>900
    assert json.loads(json.dumps(b))==b


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('strategy',('S5','S6'))
def test_cross_state_tracks_outside_window_and_failed_volume(market,role,strategy):
    value=changed(market);d=day();b=value['bary']['AFLT'];at=d+pd.Timedelta(minutes=630)
    b.loc[b.vremya==at,['open','high','low','close','volume']]=[130.,131.,129.,130.,0.]
    out=tables(role,value,f'C118:{strategy}-1');bar=int(b.index[b.vremya==d+pd.Timedelta(minutes=660)][0])
    assert not len(out['crossings'].loc[(out['crossings'].ticker=='AFLT')&(out['crossings'].bar==bar)&(out['crossings'].direction==1)])


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('missing','zero','none'))
def test_daily_evening_reason_priority(market,role,kind):
    value=changed(market);d=day();b=value['bary']['AFLT'];at=d+pd.Timedelta(minutes=1060)
    if kind=='missing':value['bary']['AFLT']=b.loc[b.vremya!=at]
    elif kind=='zero':b.loc[b.vremya==at,'volume']=0.
    else:b.loc[(b.vremya.dt.normalize()==d),'volume']=1.
    out=tables(role,value);r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    assert r.reason==kind and not r.admitted and r.stats==''
    assert (r.end_bar==-1)==(kind=='missing')


@pytest.mark.parametrize('role',ROLES)
def test_crossdate_previous_zone_not_reset(market,role):
    value=changed(market);d=day();b=value['bary']['AFLT'];previous=d-pd.Timedelta(days=1)
    b.loc[b.vremya==previous+pd.Timedelta(minutes=1120),['open','high','low','close']]=[100.,161.,99.,160.]
    b=b.loc[~((b.vremya.dt.normalize()==d)&(b.vremya.dt.hour<11))].copy()
    at=d+pd.Timedelta(minutes=660)
    b.loc[b.vremya==at,['open','high','low','close','volume']]=[95.,151.,50.,150.,3000.]
    value['bary']['AFLT']=b.reset_index(drop=True);bar=int(value['bary']['AFLT'].index[value['bary']['AFLT'].vremya==at][0])
    out=tables(role,value,'C118:S6-1')
    assert not len(out['crossings'].loc[(out['crossings'].ticker=='AFLT')&(out['crossings'].bar==bar)&(out['crossings'].direction==1)])


@pytest.mark.parametrize('role',ROLES)
def test_clean_zero_atr_is_cold_not_conflicting_error(market,role):
    value=changed(market)
    for b in value['bary'].values():b.loc[:,['open','high','low','close']]=100.
    out=tables(role,value,'C118:S6-1')
    assert out['events'].empty and not out['crossings'].qualified.any()
    assert out['positions'].position.eq(0).all()


@pytest.mark.parametrize('role',ROLES)
def test_clean_coincident_zones_keep_both_refusals(market,role):
    value=changed(market);d=pd.bdate_range('2014-10-01',periods=25)[15]
    for t,b in value['bary'].items():
        b.loc[:,['open','high','low','close']]=100.
        value['bary'][t]=b.loc[~((b.vremya.dt.normalize()==d)&(b.vremya.dt.hour<11))].reset_index(drop=True)
    out=tables(role,value,'C118:S6-1');b=value['bary']['AFLT'];bar=int(b.index[b.vremya==d+pd.Timedelta(hours=11)][0])
    rows=out['crossings'].loc[(out['crossings'].ticker=='AFLT')&(out['crossings'].bar==bar)]
    assert list(rows.direction)==[1,-1] and not rows.ready.any() and not rows.qualified.any()
    from c118_saved_policy import verify_policy
    raw={t:f.reset_index(drop=True) for t,f in out['positions'].groupby('ticker',sort=False)}
    verify_policy(out,dict(policy_id='C118:S6-1',offset=0),raw,'C118:S6-1')
