"""Independent generated C124 causal policies, whole book and immutable proof matrix."""
from pathlib import Path
from fractions import Fraction
from types import SimpleNamespace
import sys,json,hashlib,copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c124_independent_pipeline as OWN
import c124_pipeline as AUTHOR
import c124_independent_math as M
from c124_independent_early import requests
from c124_independent_rotation import rotation
from c124_independent_actor import simulate
from c124_independent_state import free
from c124_independent_fixtures import markets,TICKERS,plan
ROLES=(OWN,AUTHOR)
DAY=pd.Timestamp('2015-01-05')


def observations(times,prices=None):
    n=len(times);prices=[100.]*n if prices is None else prices
    frame=pd.DataFrame(dict(vremya=[DAY+pd.Timedelta(minutes=x) for x in times],open=prices,high=np.array(prices)+1.,low=np.array(prices)-1.,close=prices,volume=np.ones(n)*1000,div=np.zeros(n),zapret_div=False))
    frame['bar']=range(n);frame['den']=frame.vremya.dt.normalize();frame['decision_time']=frame.vremya+pd.Timedelta(minutes=10);frame['Wstd']=100.
    return frame


def cache_for(frames):
    return SimpleNamespace(raw=frames,contexts={t:dict(bars=b.copy(),standard=b.copy()) for t,b in frames.items()},
        times={(t,k):pd.DatetimeIndex(b.vremya) for t,b in frames.items() for k in (True,False)},error=None,strategy='S5')


def empty_states():return {t:dict(active=None,pending=None,bought=None,sold=None) for t in TICKERS}


def early_case():
    frames={t:observations([630,660,670,680,820]) for t in TICKERS}
    frames['AFLT']=observations([630,660,670,680,820],[110.,90.,95.,96.,97.])
    cache=cache_for(frames);cross=pd.DataFrame([dict(ticker='AFLT',bar=1,direction=-1,qualified=True,level=80.)])
    return cache,dict(crossings=cross,events=pd.DataFrame(columns=['ticker','signal_time','signal_date']))


@pytest.mark.parametrize('which,reason',(('anchor','anchor'),('anchorzero','anchor'),('level','level'),('peers','peers'),('falling','falling'),('price','price'),('lag','lag'),('valid','fixed')))
def test_early_first_fixation_reason_and_nopeers(which,reason):
    cache,generated=early_case()
    if which=='anchor':cache.times['AFLT',True]=pd.DatetimeIndex(cache.contexts['AFLT']['standard'].vremya+pd.Timedelta(minutes=1))
    elif which=='anchorzero':cache.contexts['AFLT']['standard'].loc[0,'volume']=0.
    elif which=='level':cache.contexts['AFLT']['standard'].loc[1,'Wstd']=80.
    elif which=='peers':
        for t in TICKERS[1:10]:cache.contexts[t]['standard'].loc[0,'volume']=0.
    elif which=='falling':
        for t in TICKERS[1:10]:cache.contexts[t]['standard'].loc[1,'close']=90.
    elif which=='price':cache.contexts['AFLT']['standard'].loc[2:,'close']=100.
    elif which=='lag':
        for t in TICKERS[1:]:cache.contexts[t]['standard'].loc[2:,'close']=200.
    orders,probes=requests(cache,generated,'A',0)
    expected='fixed' if which in ('price','lag') else reason
    assert probes[0]['reason']==expected
    if which in ('price','lag'):assert probes[1]['reason']==reason and not orders
    elif which=='valid':assert len(orders)==1 and probes[1]['reason']=='ready'
    else:assert not orders
    if which in ('falling','peers','lag'):
        orders,probes=requests(cache,generated,'NOPEER',0);assert len(orders)==1
        assert all(json.loads(p['witness'])['g']=={} for p in probes)


def test_exact_ratio_median_and_arbitrary_int_witness():
    x=M.ratio(2.**900,2.**-1000);assert x.numerator.bit_length()==1901
    assert M.median([Fraction(1,3),Fraction(2,3)])==Fraction(1,2)
    assert json.loads(M.canonical(dict(g={'A':str(x)})))['g']['A']==str(x)


def rotation_case():
    frames={t:observations([650,1000,1060],[100.,90.,105.]) for t in TICKERS}
    for t in ('AFLT','ALRS'):frames[t]=observations([650,1000,1060],[100.,120.,130.])
    frames['MGNT'].loc[2,'close']=110.;cache=cache_for(frames)
    events=pd.DataFrame([dict(ticker=t,signal_date=DAY,signal_time=DAY+pd.Timedelta(minutes=1070)) for t in ('AFLT','ALRS')])
    cross=pd.DataFrame([dict(ticker=t,bar=1,qualified=True,direction=1,weight=1000.) for t in ('AFLT','ALRS')])
    return cache,dict(events=events,crossings=cross)


@pytest.mark.parametrize('which,reason',(('universe','universe'),('leaders','leaders'),('retreat','retreat'),('pool','pool'),('none','none'),('swap','swap')))
def test_rotation_fixed_group_priority_and_neutral(which,reason):
    cache,g=rotation_case();states=empty_states();at=DAY+pd.Timedelta(minutes=1070)
    if which=='universe':
        for t in TICKERS[8:]:states[t]['bought']=DAY
    elif which=='leaders':cache.contexts['ALRS']['standard'].loc[1,'close']=90.
    elif which=='retreat':
        for t in ('AFLT','ALRS'):cache.contexts[t]['standard'].loc[2,'close']=110.
    elif which=='pool':
        for t in TICKERS[2:]:cache.contexts[t]['standard'].loc[1,'close']=130.
    elif which=='none':
        for t in TICKERS[2:]:cache.contexts[t]['standard'].loc[2,'close']=80.
    p=[];answer=rotation(cache,g,states,at,'B',0,free,p);assert p[0]['reason']==reason
    witness=json.loads(p[0]['witness'])
    assert witness['L']==['AFLT','ALRS']
    if which=='swap':
        assert answer==('AFLT','MGNT');n=[];neutral=rotation(cache,g,states,at,'NEUTRAL',0,free,n)
        expected=min(witness['P'],key=lambda t:hashlib.sha256(('2015-01-05|'+t).encode()).hexdigest())
        assert neutral==('AFLT',expected)


@pytest.mark.parametrize('which,reason',(('late','late'),('missing','missing'),('peers','peers'),('keep','keep'),('sell','sell'),('uncond','sell')))
def test_protection_own_open_and_exact_peer_anchor(which,reason):
    frames={t:observations([1100,1110],[100.,110.]) for t in TICKERS};frames['AFLT'].loc[1,'close']=90.
    cache=cache_for(frames);f=DAY+pd.Timedelta(minutes=1100);at=DAY+pd.Timedelta(minutes=1120)
    if which=='late':f=at
    elif which=='missing':cache.contexts['AFLT']['bars'].loc[1,'volume']=0.
    elif which=='peers':
        for t in TICKERS[1:10]:cache.contexts[t]['bars'].loc[0,'volume']=0.
    elif which=='keep':cache.contexts['AFLT']['bars'].loc[1,'close']=111.
    frames['AFLT'].loc[0,'volume']=0. # Own entry v0 must not invalidate an actual buy.
    probes=[];sell=M.protection(cache,'AFLT',dict(F=f,price=100.),at,'UNCOND' if which=='uncond' else 'C',probes)
    assert probes[0]['reason']==reason and sell==(reason=='sell')
    if reason in ('late','missing'):assert json.loads(probes[0]['witness'])==dict(own=None,g={})


def run_actor(raw,policy='REF118',early=None,error=None):
    cache=cache_for({t:raw.copy() for t in TICKERS});cache.error=error
    ev=pd.DataFrame([dict(ticker='AFLT',signal_time=DAY+pd.Timedelta(minutes=1070),signal_date=DAY)])
    generated=dict(events=ev,crossings=pd.DataFrame(columns=['ticker','bar','qualified','direction','weight']))
    horizon=error[0] if error else max(raw.vremya)+pd.Timedelta(minutes=10)
    return simulate(cache,generated,policy,0,horizon,[] if early is None else early,[])


@pytest.mark.parametrize('kind',('gap_v0','div','expired','pending','missing_fill'))
def test_night_execution_once_and_expiry(kind):
    b=observations([1060,1100,1110,1140,1440+630]);b.loc[1,['open','high','low','close','volume']]=[50.,51.,49.,50.,0.]
    if kind=='div':b.loc[1,'zapret_div']=True
    elif kind=='expired':b=b.loc[~b.bar.isin([1,2])].reset_index(drop=True)
    elif kind=='pending':b=b.iloc[:1].copy()
    elif kind=='missing_fill':b.loc[1,'vremya']=DAY+pd.Timedelta(minutes=1105)
    b['bar']=range(len(b));b['den']=b.vremya.dt.normalize();b['decision_time']=b.vremya+pd.Timedelta(minutes=10)
    _,t=run_actor(b);order=t['orders'].iloc[0]
    expected='div' if kind=='div' else 'expired' if kind=='expired' else 'pending' if kind=='pending' else 'filled'
    assert order.status==expected
    if expected=='filled':assert len(t['ledger'])==2 and t['ledger'].fee.sum()==.001
    else:assert t['ledger'].empty


def test_target_without_open_before17_uses_mandatory_time():
    b=observations([680,690,1030]);b.loc[1,'close']=120.
    early=[dict(ticker='AFLT',time=DAY+pd.Timedelta(minutes=680),W=110.)]
    _,t=run_actor(b,'EARLY',early);assert t['ledger'].reason.tolist()==['entry','time']
    assert t['ledger'].timestamp.iloc[-1]==DAY+pd.Timedelta(minutes=1030)


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    out=dict(market);out['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return out


def tables(role,market,name='C124:S5-1',**options):return role.central_result(market,name,**options)['views']['primary']['tables']


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',([0],True,.0,2))
def test_invalid_offset(role,market,offset):
    with pytest.raises(ValueError):role.central_result(market,'C124:S5-1',offset=offset)


@pytest.mark.parametrize('role',ROLES)
def test_calendar_and_policy_years_and_diagnostic_offset(role,market):
    for options in (dict(years=[2015]),dict(years=[True]),dict(offset=1)):
        with pytest.raises(ValueError):role.central_result(market,'C124:REF118-S5',**options)
    for bad in (None,pd.DatetimeIndex([]),market['dni'][1:]):
        x=dict(market)
        if bad is None:x.pop('dni')
        else:x['dni']=bad
        with pytest.raises(ValueError):role.central_result(x,'C124:S5-1')


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c124_generated import markets,synthetic_provenance
    from c124_reproduce import operations
    from c124_stage import run_stage
    from c124_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c124_both_'+str(cash));full,standard,original,_=markets(cash=cash);outputs={}
    for role,module in (('author',AUTHOR),('independent',OWN)):
        outputs[role]=out/role;result=run_stage(outputs[role],module.callbacks(full,standard,original,operations()),synthetic_provenance(full),role=role,scorer=module.score_result)
        for name in OWN.CENTRES:
            metrics=result[name]['primary'];assert len(metrics['years'])==7
            if cash:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    comparison=compare_saved(outputs['author'],outputs['independent'])
    assert comparison['money_views']==24 and comparison['position_arrays']==408
    return outputs,comparison,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive;assert compared['money_views']==24 and compared['position_arrays']==408
    print('C124_BOTH_CASH_PASS' if cash else 'C124_BOTH_POSITIVE_PASS',flush=True)


def primary(out,name='C124:S5-1'):
    event=next(json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines() if json.loads(s).get('status')=='SUCCESS' and json.loads(s).get('name')==name)
    return out/event['manifest']


def loaded(out,name='C124:S5-1'):
    view=json.loads(primary(out,name).read_text())['views']['primary']
    return {k:pd.read_parquet(out/r['path']) for k,r in view['artifacts'].items()},view['metadata']


@pytest.mark.parametrize('which',('positions','crossings','evening','events','decisions','orders','ledger','probes'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c124_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    record=json.loads(primary(target).read_text())['views']['primary']['artifacts'][which];path=target/record['path'];f=pd.read_parquet(path)
    if len(f):f=f.drop(index=len(f)//2)
    else:f['foreign']=[]
    f.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('witness','decision_time','selected','order_status','fee','ledger_clock','source_level','position'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c124_saved_policy import verify_policy
    from c114_saved_policy import verify_source
    outputs,_,cash=both_archive;items,meta=loaded(outputs['independent']);raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    if cash:items['probes'].loc[0]=dict(ticker='AFLT',timestamp=DAY,kind='low',reason=which,witness='{}')
    elif which=='witness':items['probes'].loc[0,'witness']='{}'
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='selected':items['decisions'].loc[0,'selected']=not bool(items['decisions'].loc[0,'selected'])
    elif which=='order_status':items['orders'].loc[0,'status']='pending'
    elif which=='fee':items['ledger'].loc[0,'fee']+=.00001
    elif which=='ledger_clock':items['ledger'].loc[0,'timestamp']+=pd.Timedelta(minutes=1)
    elif which=='source_level':items['source_native'].loc[items['source_native'].R3.first_valid_index(),'R3']+=.01
    else:items['positions'].loc[0,'position']=.5
    with pytest.raises((ValueError,AssertionError,KeyError)):
        checked=verify_source(items,meta,'S5');verify_policy(items,meta,checked,'C124:S5-1','primary')


def test_saved_only_no_controller_or_assembler(both_archive,monkeypatch):
    from c124_saved import verify_artifacts
    import c124_execution,c124_independent_actor,c118_sides,c118_independent_source,c104_book,c107_independent_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed financial strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'execute'),(OWN,'simulate'),(AUTHOR,'evaluate'),(OWN,'crossings'),(OWN,'evening'),(OWN,'requests'),(AUTHOR,'assemble'),(OWN,'assemble'),(c124_execution,'execute'),(c124_independent_actor,'simulate'),(c118_sides,'evaluate'),(c118_independent_source,'crossings'),(c118_independent_source,'evening'),(c104_book,'assemble'),(c107_independent_book,'assemble')):monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==24


@pytest.mark.parametrize('which',('div','expired','filled'))
def test_early_fallback_only_without_actual_purchase(which):
    b=observations([680,690,780,1060,1100,1440+630]);b.loc[1,'close']=120.
    if which=='div':b.loc[0,'zapret_div']=True
    elif which=='expired':b=b.loc[b.bar>=3].reset_index(drop=True);b['bar']=range(len(b))
    early=[dict(ticker='AFLT',time=DAY+pd.Timedelta(minutes=680),W=110.)]
    _,t=run_actor(b,'A',early);d=t['decisions'];orders=t['orders']
    if which=='filled':assert d.reason.tolist()==['selected','blocked'] and orders.route.tolist()==['EARLY']
    else:assert d.reason.tolist()==['selected','selected'] and orders.status.tolist()==[which,'filled']


@pytest.mark.parametrize('boundary',(80.,100.))
def test_early_open_interval_is_strict(boundary):
    cache,g=early_case();cache.contexts['AFLT']['standard'].loc[2:,'close']=boundary
    orders,probes=requests(cache,g,'A',0);assert not orders and all(p['reason']=='price' for p in probes[1:])


def test_early_exact_peer_tie_and_offset_changes_only_E_end():
    cache,g=early_case()
    for t in TICKERS[1:]:cache.contexts[t]['standard'].loc[:1,'close']=90.;cache.contexts[t]['standard'].loc[2:,'close']=[95.,96.,97.]
    orders,p=requests(cache,g,'A',0);assert not orders and p[1]['reason']=='lag'
    cache,g=early_case()
    for t in cache.raw:
        for key in ('bars','standard'):
            b=cache.contexts[t][key];b['vremya']+=pd.Timedelta(minutes=120);b['decision_time']+=pd.Timedelta(minutes=120)
        for flag in (True,False):cache.times[t,flag]=pd.DatetimeIndex(cache.contexts[t]['bars'].vremya)
    assert not requests(cache,g,'A',0)[0] and len(requests(cache,g,'A',1)[0])==1


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('field,minute',(('open',1100),('high',1100),('close',1060)))
def test_late_damage_boundary_history(market,role,field,minute):
    value=changed(market);d=next(d for d,k in sorted(plan().items()) if d.year==2015 and k==3)
    b=value['bary']['AFLT'];at=d+pd.Timedelta(minutes=minute);b.loc[b.vremya==at,field]=float('nan')
    with pytest.raises(ValueError) as err:role.central_result(value,'C124:S5-3')
    partial=err.value.c124_partial;assert {'crossings','evening','events','decisions','orders','ledger','probes'}.issubset(partial)
    ledger=partial['ledger'];limit=at if field=='open' else at+pd.Timedelta(minutes=10)
    assert ledger.timestamp.lt(limit).all()
    if field=='high':assert ((ledger.ticker=='AFLT')&(ledger.timestamp==at)&(ledger.reason=='entry')).any()
    if field=='open':assert not ((ledger.ticker=='AFLT')&(ledger.timestamp==at)).any()


@pytest.mark.parametrize('role',ROLES)
def test_future_edit_and_ticker_permutation_preserve_earlier_evidence(market,role):
    value=changed(market)
    for b in value['bary'].values():b.loc[b.vremya.dt.year>=2021,['open','high','low','close']]*=2
    value['bary']=dict(reversed(list(value['bary'].items())))
    before=tables(role,market,'C124:S5-2');after=tables(role,value,'C124:S5-2')
    for key,time in (('decisions','decision_time'),('orders','decision_time'),('ledger','timestamp'),('probes','timestamp')):
        early=lambda f:f.loc[f[time].dt.year<2021].sort_values(f.columns.tolist()).reset_index(drop=True)
        pd.testing.assert_frame_equal(early(before[key]),early(after[key]),check_dtype=False)


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c124_stage import guarded
    from c124_store import RunStore
    from c124_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);d=next(d for d,k in sorted(plan().items()) if d.year==2015 and k==3)
    b=value['bary']['AFLT'];b.loc[b.vremya==d+pd.Timedelta(minutes=1110),'high']=np.nan
    name='C124:S5-3';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text());assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'crossings','evening','events','decisions','orders','ledger','probes'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_reference_exact_to_frozen118(market,strategy):
    import c118_independent_pipeline as REF
    before=tables(OWN,market,'C124:REF118-'+strategy);after=REF.central_result(market,'C118:'+strategy+'-1')['views']['primary']['tables']
    for key in ('crossings','evening','events','positions','dni','trades','rate','best5_selected','best5_ranking','best5_reduced_days'):
        pd.testing.assert_frame_equal(before[key],after[key],check_dtype=False)


@pytest.mark.parametrize('offset',(-1,1))
def test_neighbours_same_sources_and_exact_new_science(market,offset):
    for number in (1,2,3):
        name=f'C124:S5-{number}';a=tables(AUTHOR,market,name,offset=offset);b=tables(OWN,market,name,offset=offset)
        for key in ('crossings','evening','events','decisions','orders','ledger','probes'):
            cols=a[key].columns.tolist()
            pd.testing.assert_frame_equal(a[key].sort_values(cols).reset_index(drop=True),b[key].sort_values(cols).reset_index(drop=True),check_dtype=False)


def test_genuine_branches_and_diagnostic_alternatives(both_archive):
    outputs,_,cash=both_archive
    for s in ('S5','S6'):
        a,_=loaded(outputs['independent'],f'C124:{s}-1');b,_=loaded(outputs['independent'],f'C124:{s}-2');c,_=loaded(outputs['independent'],f'C124:{s}-3')
        if cash:
            assert a['probes'].empty and b['probes'].empty and c['probes'].empty
            continue
        assert a['probes'].reason.eq('fixed').any() and a['probes'].reason.eq('ready').any()
        assert a['ledger'].reason.eq('target').any() and b['decisions'].route.eq('SWAP').any() and c['ledger'].reason.eq('early_exit').any()
        neutral,_=loaded(outputs['independent'],'C124:NEUTRAL-'+s);uncond,_=loaded(outputs['independent'],'C124:UNCOND-'+s);early,_=loaded(outputs['independent'],'C124:EARLY-'+s)
        assert neutral['decisions'].route.eq('SWAP').any() and uncond['ledger'].reason.eq('early_exit').sum()>c['ledger'].reason.eq('early_exit').sum()
        assert early['decisions'].route.eq('EARLY').all() and len(early['ledger'])>0
