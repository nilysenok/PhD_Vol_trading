"""C121 independent fractional lifecycle, exact controls, money and durable saved checks."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,copy
import numpy as np
import pandas as pd
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c121_independent_pipeline as OWN
import c121_pipeline as AUTHOR
from c121_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


def bars(stamps,close=None,opens=None,volumes=None,ban=None):
    n=len(stamps);c=np.array(close if close is not None else [110.]*n,float);o=np.array(opens if opens is not None else c,float)
    return pd.DataFrame(dict(vremya=pd.to_datetime(stamps),open=o,high=np.maximum(o,c)+1.,low=np.minimum(o,c)-1.,close=c,
        volume=volumes if volumes is not None else np.ones(n),div=np.zeros(n),zapret_div=ban if ban is not None else np.zeros(n,bool)))


def source(ticker='X',strategy='S5',stamp='2015-01-06T11:10',bar=0,L=100.,reason='ready'):
    at=pd.Timestamp(stamp)
    return dict(ticker=ticker,source_id=f'B0|{strategy}|{ticker}|{at.isoformat()}',strategy=strategy,bar=bar,
        signal_time=at,signal_start=at-pd.Timedelta(minutes=10),signal_date=at.normalize(),L_star=L,Q0=1.,reason=reason,admission_ready=reason=='ready')


def actor(role,raw,events,name='C121:S5-1',offset=0,damage=None):
    frame=pd.DataFrame(events);horizon=damage[0] if damage else max(b.vremya.max() for b in raw.values())+pd.Timedelta(minutes=10)
    if role is OWN:
        from c121_independent_actor import simulate
        _,kind=OWN.definition(name);return simulate(SimpleNamespace(raw=raw,error=damage),frame,kind,offset,horizon)
    from c121_execution import execute
    tables=dict(events=frame);return execute(raw,name,offset,tables,damage),tables


def compare_actor(raw,events,name='C121:S5-1',offset=0):
    x,a=actor(OWN,raw,events,name,offset);y,b=actor(AUTHOR,raw,events,name,offset)
    for t in x:np.testing.assert_array_equal(x[t],y[t])
    for k in ('decisions','ledger','actions','modes'):
        keys=['timestamp','mode'] if k=='modes' else ['ticker','bar'] if 'bar' in a[k] else ['ticker','timestamp','action']
        pd.testing.assert_frame_equal(a[k].sort_values(keys).reset_index(drop=True),b[k].sort_values(keys).reset_index(drop=True),check_dtype=False)
    return x,a


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_actual_add_and_whole_exit(strategy):
    raw={'X':bars(['2015-01-06T11:00','2015-01-06T11:10','2015-01-06T11:20','2015-01-07T10:30'],[110.,120.,120.,120.],[110.,110.,120.,120.])}
    x,t=compare_actor(raw,[source(strategy=strategy)],f'C121:{strategy}-1')
    assert list(x['X'])==[0.,.5,1.,0.] and list(t['ledger'].reason)==['entry','add','exit']
    assert t['actions'].action.tolist()==['add'] and t['ledger'].fee.sum()==.001


@pytest.mark.parametrize('offset',(-1,0,1))
def test_credit_threshold_separate_sums_after_entry_fee(monkeypatch,offset):
    from c121_independent_state import credit
    a=dict(event=source(),T0=pd.Timestamp('2015-01-07T10:30'),G=0.,K=0.,add=False)
    state=dict(active=a,target=None);log=[];d=dict(open=np.array([100.]),close=np.array([101.]),div=np.array([0.]),volume=np.array([1.]))
    monkeypatch.setattr(np,'log',lambda value:.0015)
    credit(state,d,0,np.array([.5]),pd.Timestamp('2015-01-06T11:20'),'X',offset,log)
    assert a['G']==.00075 and a['K']==.00025 and bool(log)==(offset<=0)


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('condition',('good','equal','missing','zero'))
def test_exact_renewal_and_no_stale_substitute(strategy,condition):
    deadline=pd.Timestamp('2015-01-07T10:30' if strategy=='S5' else '2015-01-07T10:10')
    before=deadline-pd.Timedelta(minutes=10);stamps=[pd.Timestamp('2015-01-06T11:00'),pd.Timestamp('2015-01-06T11:10'),before,deadline,deadline.normalize()+pd.Timedelta(hours=18)]
    raw={'X':bars(stamps,[110.,110.,120.,120.,120.])}
    if condition=='equal':raw['X'].loc[2,'close']=110.
    elif condition=='missing':raw['X']=raw['X'].drop(index=2).reset_index(drop=True)
    elif condition=='zero':raw['X'].loc[2,'volume']=0.
    _,t=compare_actor(raw,[source(strategy=strategy)],f'C121:{strategy}-2')
    assert ('renew' in t['actions'].action.tolist())==(condition=='good')
    assert ('renew' in t['ledger'].reason.tolist())==(condition=='good')


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_overdue_renewal_skips_phantom_partial(strategy):
    cap=pd.Timestamp('2015-01-07T10:30' if strategy=='S5' else '2015-01-07T10:10')
    raw={'X':bars(['2015-01-06T11:00','2015-01-06T11:10',cap-pd.Timedelta(minutes=10),'2015-01-07T18:20'],[110.,110.,120.,130.])}
    x,t=compare_actor(raw,[source(strategy=strategy)],f'C121:{strategy}-2')
    assert t['actions'].action.tolist()==['renew'] and t['ledger'].reason.tolist()==['entry','exit']
    assert t['ledger'].fee.sum()==.001 and list(x['X'])==[0.,1.,1.,0.]


def test_add_cancelled_by_cap_and_div_ban_is_one_shot():
    raw={'X':bars(['2015-01-06T11:00','2015-01-06T11:10','2015-01-07T10:30'],[110.,120.,120.],[110.,110.,120.])}
    _,t=compare_actor(raw,[source()]);assert t['actions'].action.tolist()==['add'] and t['ledger'].reason.tolist()==['entry','exit']
    raw={'X':bars(['2015-01-06T11:00','2015-01-06T11:10','2015-01-06T11:20','2015-01-06T11:30'],[110.,120.,120.,130.],[110.,110.,120.,130.],ban=[False,False,True,False])}
    x,t=compare_actor(raw,[source()]);assert x['X'][-1]==.5 and list(t['actions'].action)==['add','div']


@pytest.mark.parametrize('kind',('expiry','div','pending'))
def test_initial_unfilled_entry_clock_without_own_bar(kind):
    own=['2015-01-06T11:00'] if kind!='div' else ['2015-01-06T11:00','2015-01-06T11:10']
    raw={'X':bars(own,ban=[False,True] if kind=='div' else None),'Y':bars(['2015-01-06T17:50' if kind=='expiry' else '2015-01-06T11:10'])}
    _,t=compare_actor(raw,[source()],'C121:B0-S5')
    assert t['ledger'].empty and t['decisions'].selected.tolist()==[True]
    assert list(t['actions'].action)==(['expired'] if kind=='expiry' else ['div'] if kind=='div' else [])


def three_c():
    x=bars(['2015-01-06T11:00','2015-01-06T11:10','2015-01-06T11:40'],[110.,110.,110.])
    y=bars(['2015-01-06T11:00','2015-01-06T11:10','2015-01-06T11:20','2015-01-06T11:30','2015-01-06T11:40'],[110.,110.,90.,110.,110.])
    return dict(X=x,Y=y,Z=y.copy()),[source(ticker=t) for t in ('X','Y','Z')]


def test_collective_modes_async_target_netting_and_age20():
    raw,e=three_c();x,t=compare_actor(raw,e,'C121:S5-3')
    assert list(t['modes']['mode'])==['RED','NORMAL']
    xl=t['ledger'].loc[t['ledger'].ticker=='X'];assert xl.reason.tolist()==['entry']
    yl=t['ledger'].loc[t['ledger'].ticker=='Y'];assert yl.reason.tolist()==['entry','reduce','restore']
    assert yl.fee.sum()==.001 and x['X'][-1]==1.


def test_zero_quote_does_not_replace_old_positive_and_all_fresh_required():
    raw,e=three_c();raw['X'].loc[1,'volume']=0.
    _,t=compare_actor(raw,e,'C121:S5-3')
    assert list(t['modes']['mode'])==['RED','NORMAL']
    assert t['modes'].timestamp.iloc[-1]==pd.Timestamp('2015-01-06T11:50') # old quote stale at11:40


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return value


def tables(role,market,name='C121:S5-1',**options):return role.central_result(market,name,**options)['views']['primary']['tables']


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_genuine_all_six_native_fractional_parity(market,strategy,mechanism):
    name=f'C121:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
    assert b['ledger'].reason.eq('entry').sum()>0 and b['ledger'].reason.eq('exit').sum()>0
    expected={1:'add',2:'renew',3:'reduce'}[mechanism];assert b['ledger'].reason.eq(expected).any()
    if mechanism==3:
        assert b['ledger'].reason.eq('restore').any() and set(b['modes']['mode'])=={'RED','NORMAL'}
        assert b['modes'].active.eq(0).any()
    for key in ('events','decisions','ledger','actions','modes'):
        sort=['timestamp','mode'] if key=='modes' else ['ticker','bar'] if 'bar' in b[key] else ['ticker','timestamp','action']
        pd.testing.assert_frame_equal(a[key].sort_values(sort).reset_index(drop=True),b[key].sort_values(sort).reset_index(drop=True),check_dtype=False)
    assert b['positions'].loc[b['positions'].vremya.dt.year<2015,'position'].eq(0).all()


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_B0_half_is_one_clock_and_scaled_money(market,strategy):
    cache=OWN.SourceCache();result=OWN.central_result(market,'C121:B0-'+strategy,cache=cache)['views']
    assert set(result)=={'primary','half'} and len(cache.sources)==1
    p,h=(result[k]['tables'] for k in ('primary','half'))
    np.testing.assert_array_equal(h['positions'].position,p['positions'].position*.5)
    for k in ('net','eksp','komissiya','oborot'):np.testing.assert_allclose(h['dni'][k],p['dni'][k]*.5,rtol=0,atol=2e-12)
    pd.testing.assert_frame_equal(p['events'],h['events'])


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',(-1,0,1))
def test_neighbours(market,role,offset):
    assert len(tables(role,market,offset=offset)['ledger'])>0


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',(True,0.,2,-2,'0'))
def test_strict_offset(market,role,offset):
    with pytest.raises(ValueError):tables(role,market,offset=offset)


@pytest.mark.parametrize('role',ROLES)
def test_diagnostic_offset_forbidden(market,role):
    with pytest.raises(ValueError):tables(role,market,'C121:B0-S5',offset=1)


def fraction_market(market):
    value=dict(market);b=bars(['2015-01-06T11:00','2015-01-06T11:10','2015-01-06T11:20','2015-01-07T10:00','2015-01-07T10:10'])
    b.loc[3,'div']=.01;value['bary']={t:b.copy() for t in market['bary']}
    positions={t:np.zeros(5) for t in value['bary']};positions['AFLT']=np.array([0.,.5,1.,.25,0.])
    return value,positions


def test_fractional_whole_campaign_fee_daymax_and_W5(market):
    from c121_independent_book import assemble
    from c_ispolnenie import v_dni
    value,x=fraction_market(market);t=assemble(value,x);d=t['dni'].loc[t['dni'].ticker=='AFLT']
    expected=v_dni(value['bary']['AFLT'].assign(den=value['bary']['AFLT'].vremya.dt.normalize()),x['AFLT'])
    for key in ('net','eksp','komissiya','oborot'):np.testing.assert_allclose(d[key],expected[key],atol=2e-12,rtol=0)
    assert len(t['trades'])==1 and d.komissiya.sum()==.001 and d.eksp.iloc[-1]==1.
    assert abs(t['trades'].rezultat.iloc[0]-(.0087-.001))<2e-12
    assert abs(t['trades'].rezultat.iloc[0]-d.net.sum())<2e-12
    assert len(t['best5_selected'])==1 and abs(t['best5_reduced_days'].net.sum())<2e-12


def test_old_binary_guard_unchanged(market):
    from c107_independent_book import assemble as old
    value,x=fraction_market(market)
    with pytest.raises(ValueError,match='binary'):old(value,x)


@pytest.mark.parametrize('bad',(-.5,1.1,np.nan,np.inf))
def test_fractional_domain_guard(market,bad):
    from c121_independent_book import assemble
    value,x=fraction_market(market);x['AFLT'][1]=bad
    with pytest.raises(ValueError):assemble(value,x)


@pytest.mark.parametrize('role',ROLES)
def test_source_reasons_precede_occupied_and_warmup(role):
    b=bars(['2014-12-30T11:00','2015-01-06T11:00','2015-01-06T11:10'])
    e=[source(stamp='2014-12-30T11:10',bar=0),source(stamp='2015-01-06T11:10',bar=1,reason='window')]
    _,t=actor(role,dict(X=b),e,'C121:B0-S5')
    assert list(t['decisions'].reason)==['warmup','window'] and t['ledger'].empty


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('phase',(0,1))
def test_same_T_error_preserves_decision_only_after_good_close(role,phase):
    raw=dict(X=bars(['2015-01-06T11:00','2015-01-06T11:10']))
    stamp=pd.Timestamp('2015-01-06T11:10');damage=(stamp,phase,'X',1,'open' if phase else 'close')
    _,t=actor(role,raw,[source()],'C121:B0-S5',damage=damage)
    assert len(t['decisions'])==phase and t['ledger'].empty


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('phase',(0,1))
def test_calendar_T0_stops_on_bad_close_but_survives_bad_open(market,role,phase):
    value=changed(market);d=pd.Timestamp('2015-01-07');at=d+pd.Timedelta(minutes=630 if phase else 620)
    b=value['bary']['AFLT'];b.loc[b.vremya==at,'open' if phase else 'high']=-1. if phase else np.nan
    with pytest.raises(ValueError) as error:role.central_result(value,'C121:ROLL-S5')
    p=error.value.c121_partial;renew=p['actions'].loc[p['actions'].action=='renew']
    assert bool(len(renew))==bool(phase)
    assert not p['ledger'].reason.eq('renew').any()


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c121_generated import markets,synthetic_provenance
    from c121_reproduce import operations
    from c121_stage import run_stage
    from c121_compare import compare_saved
    out=tmp_path_factory.mktemp('c121_both_'+str(request.param));full,standard,original,_=markets(cash=request.param)
    outputs={}
    for role,module in (('author',AUTHOR),('independent',OWN)):
        outputs[role]=out/role
        result=run_stage(outputs[role],module.callbacks(full,standard,original,operations()),synthetic_provenance(full),role=role,scorer=module.score_result)
        for name in OWN.CENTRES:
            metrics=result[name]['primary'];assert len(metrics['years'])==7
            if request.param:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    comparison=compare_saved(outputs['author'],outputs['independent'])
    assert comparison['money_views']==20 and comparison['position_arrays']==340
    return outputs,comparison,request.param


def test_generated_both(both_archive):
    _,compared,cash=both_archive
    assert compared['money_views']==20 and compared['position_arrays']==340
    print('C121_BOTH_CASH_PASS' if cash else 'C121_BOTH_POSITIVE_PASS',flush=True)


def primary(out,name='C121:S5-1'):
    rows=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    return out/next(r['manifest'] for r in rows if r['status']=='SUCCESS' and r['name']==name)


@pytest.mark.parametrize('which',('positions','events','decisions','ledger','actions','modes','trades'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c121_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    view=json.loads(primary(target).read_text())['views']['primary'];record=view['artifacts'][which]
    path=target/record['path'];f=pd.read_parquet(path)
    if len(f):f=f.drop(index=len(f)//2)
    else:f['foreign']=[]
    f.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


def cash_corruption(items,which):
    stamp=pd.Timestamp('2015-01-06T11:10')
    if which.startswith('mode'):
        items['modes']=pd.DataFrame([dict(timestamp=stamp,mode='RED',active=2,below=2,above=0)])
    elif which=='credit_source':
        i=items['source_native'].index[items['source_native'].R3.notna()][0];items['source_native'].loc[i,'R3']+=1.
    elif which=='split_campaign':
        row=dict(ticker='AFLT',vhod=stamp,vyhod=stamp+pd.Timedelta(days=1),storona='long',ves=1.,cena_vhoda=100.,cena_vyhoda=100.,barov=1,rezultat=.1,prichina='',trade_id=0)
        items['trades']=pd.DataFrame([row],columns=items['trades'].columns)
    elif which=='position':items['positions'].loc[0,'position']=.5
    elif which in ('fee','reduce_fee'):
        items['ledger']=pd.DataFrame([dict(ticker='AFLT',source_id='fake',bar=0,timestamp=stamp,old_x=1.,x=.5,fee=.00025,price=100.,reason='reduce')])
    else:items['actions']=pd.DataFrame([dict(ticker='AFLT',source_id='fake',timestamp=stamp,action='add' if which=='add_clock' else 'renew')])


@pytest.mark.parametrize('mechanism,which',((1,'add_clock'),(1,'fee'),(1,'position'),(1,'split_campaign'),(1,'credit_source'),
    (2,'renew_clock'),(2,'renew_removed'),(3,'mode_below'),(3,'mode_clock'),(3,'mode_removed'),(3,'reduce_fee')))
def test_resealed_leaf_corruptions(both_archive,mechanism,which):
    from c121_saved_policy import verify_policy
    from c110_saved_source import verify_source
    outputs,_,cash=both_archive
    root=outputs['independent'];name=f'C121:S5-{mechanism}';view=json.loads(primary(root,name).read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:
        cash_corruption(items,which)
    elif which in ('add_clock','renew_clock'):items['actions'].loc[0,'timestamp']+=pd.Timedelta(minutes=1)
    elif which in ('fee','reduce_fee'):
        i=items['ledger'].index[items['ledger'].reason=='reduce'][0] if which=='reduce_fee' else 0
        items['ledger'].loc[i,'fee']+=.00001
    elif which=='position':
        i=items['positions'].index[items['positions'].position>0][0];items['positions'].loc[i,'position']=.75
    elif which=='credit_source':items['events'].loc[0,'L_star']+=1.
    elif which=='split_campaign':
        r=items['trades'].iloc[[0]].copy();r.rezultat*=.5;items['trades'].loc[0,'rezultat']*=.5
        items['trades']=pd.concat([items['trades'],r],ignore_index=True)
    elif which=='renew_removed':items['actions']=items['actions'].iloc[1:].reset_index(drop=True)
    elif which=='mode_below':items['modes'].loc[0,'below']+=1
    elif which=='mode_clock':items['modes'].loc[0,'timestamp']+=pd.Timedelta(minutes=1)
    else:items['modes']=items['modes'].iloc[1:].reset_index(drop=True)
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    with pytest.raises((ValueError,AssertionError,KeyError)):
        checked=verify_source(items,view['metadata'],'S5')
        verify_policy(items,view['metadata'],checked,name,'primary')


def test_saved_only_no_controller_or_assembler(both_archive,monkeypatch):
    from c121_saved import verify_artifacts
    import c121_execution,c121_independent_actor,c121_independent_state,c121_independent_book,c107_independent_book,c104_book
    import c110_source,c112_independent_source,c115_independent_source
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier replayed actual strategy')
    for m,n in ((AUTHOR,'central_result'),(AUTHOR,'assemble'),(AUTHOR,'execute'),(OWN,'central_result'),(OWN,'assemble'),(OWN,'simulate'),
        (AUTHOR,'generate'),(OWN,'source_tables'),(c110_source,'generate'),(c112_independent_source,'generate'),
        (c115_independent_source,'native'),(c115_independent_source,'source_tables'),
        (c121_execution,'execute'),(c121_execution.Controller,'opening'),(c121_execution.Controller,'close'),
        (c121_independent_actor,'simulate'),(c121_independent_actor,'credit'),(c121_independent_actor,'vote'),(c121_independent_actor,'timer'),
        (c121_independent_state,'credit'),(c121_independent_state,'vote'),(c121_independent_state,'timer'),
        (c121_independent_book,'assemble'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(m,n,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==20


@pytest.mark.parametrize('role',ROLES)
def test_durable_partial_error_attempt(market,tmp_path,role):
    from c121_stage import guarded
    from c121_store import RunStore
    from c121_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);at=pd.Timestamp('2015-01-06T11:30');b=value['bary']['AFLT'];b.loc[b.vremya==at,'high']=np.nan
    name='C121:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'events','decisions','ledger','actions','modes'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()


def test_mode_one_active_freezes_then_empty_resets():
    from c121_independent_state import vote
    states={t:dict(x=1.,active=dict(event=source(ticker=t)),target=None,pending=None,exit=False) for t in ('X','Y')}
    at=pd.Timestamp('2015-01-06T11:30');log=[];quotes={t:(at,90.) for t in states}
    mode=vote(states,quotes,at,'NORMAL',0,log);assert mode=='RED' and log[-1]['active']==2
    states['Y']['x']=0.;quotes['X']=(at,110.)
    mode=vote(states,quotes,at,mode,0,log);assert mode=='RED' and len(log)==1
    states['X']['x']=0.;mode=vote(states,quotes,at,mode,0,log)
    assert mode=='NORMAL' and log[-1]==dict(timestamp=at,mode='NORMAL',active=0,below=0,above=0)


def test_mode_restore_div_ban_not_retried_without_new_switch():
    raw,e=three_c()
    for t in ('Y','Z'):
        raw[t]=pd.concat([raw[t],bars(['2015-01-06T11:50'])],ignore_index=True)
    raw['Y'].loc[raw['Y'].vremya==pd.Timestamp('2015-01-06T11:40'),'zapret_div']=True
    x,t=compare_actor(raw,e,'C121:S5-3')
    assert x['Y'][-1]==.5 and list(t['actions'].action)==['div']
    assert t['ledger'].loc[t['ledger'].ticker=='Y'].reason.tolist()==['entry','reduce']


@pytest.mark.parametrize('role',ROLES)
def test_future_edit_and_ticker_permutation_preserve_earlier_actions(market,role):
    value=changed(market)
    for b in value['bary'].values():b.loc[b.vremya.dt.year>=2021,'volume']*=2
    value['bary']=dict(reversed(list(value['bary'].items())))
    a=tables(role,market);b=tables(role,value)
    for key in ('decisions','ledger','actions','modes'):
        time='decision_time' if key=='decisions' else 'timestamp'
        keys=['timestamp','mode'] if key=='modes' else ['ticker','bar'] if 'bar' in a[key] else ['ticker','timestamp','action']
        early=lambda f:f.loc[f[time]<pd.Timestamp('2021-01-01')].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(early(a[key]),early(b[key]),check_dtype=False)
