"""Generated independent C128 state, peer, REF and immutable archive checks."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,copy,math
import numpy as np
import pandas as pd
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c128_independent_pipeline as OWN
from c128_independent_day import prepare,generate
from c128_independent_prior import conflicts,pair_index,prior,encoded,AUDIT
from c128_independent_actor import execute
from c128_independent_fixtures import markets,TICKERS,plan
from c114_independent_source import EVENT
DAY=pd.Timestamp('2015-01-05')


def fake():
    out={}
    for t in TICKERS:
        b=pd.DataFrame(dict(vremya=[DAY+pd.Timedelta(minutes=m) for m in (650,660,670,680,1050)],bar=range(5),
            close=[110.,80. if t=='AFLT' else 90.,85. if t=='AFLT' else 95.,110.,110.],volume=[1.,2.,1.,1.,1.],R3=100.,A14=10.,Vbar20=1.,Wstd=100.,A20=10.,Q0=100.))
        out[t]=dict(standard=b)
    return out


def scan(ctx=None,name='C128:S6-1',offset=0,horizon=None,error=None):
    data=prepare(fake() if ctx is None else ctx);return generate(data,name,offset,DAY+pd.Timedelta(hours=18) if horizon is None else horizon,error)


def row(audit,t='AFLT'):return json.loads(audit.loc[audit.ticker==t,'detail'].iloc[0])


@pytest.mark.parametrize('name,status,bar',(('C128:ALL-S6','immediate',1),('C128:BROAD-S6','immediate',1),('C128:S6-1','recovery',2)))
def test_first_peer_event_and_recovery(name,status,bar):
    events,audit,first=scan(name=name);r=row(audit)
    assert r['status']==status and r['last']==bar and len(r['group'])==16
    e=events.loc[events.ticker=='AFLT'].iloc[0];assert e.bar==bar and e.signal_time==DAY+pd.Timedelta(minutes=660+10*bar)
    assert first['AFLT',DAY]==DAY+pd.Timedelta(minutes=670)


@pytest.mark.parametrize('count,expected',((7,'narrow'),(8,'narrow'),(9,'recovery'),(16,'recovery')))
def test_breadth_fixed_denominator(count,expected):
    ctx=fake()
    for t in TICKERS[1+count:]:ctx[t]['standard'].loc[1,'close']=110.
    events,audit,_=scan(ctx);assert row(audit)['status']==expected
    assert bool((events.ticker=='AFLT').any())==(expected=='recovery')


@pytest.mark.parametrize('votes,expected',((7,'cancel'),(8,'cancel'),(9,'recovery'),(16,'recovery')))
def test_fixed_recovery_group_and_missing_votes(votes,expected):
    ctx=fake()
    for t in TICKERS[1+votes:]:ctx[t]['standard'].loc[2,'volume']=0.
    _,audit,_=scan(ctx);r=row(audit);assert r['status']==expected and len(r['group'])==16


@pytest.mark.parametrize('which',('equal','v0','cancel_before_votes'))
def test_vwap_cancel_before_peer_vote(which):
    ctx=fake();ctx['AFLT']['standard'].loc[2,'close']=100.
    if which=='v0':ctx['AFLT']['standard'].loc[2,'volume']=0.
    _,audit,_=scan(ctx);assert row(audit)['status']=='cancel' and row(audit)['last']==2


@pytest.mark.parametrize('which',('missing_previous','zero_previous','zero_current','not_ready','zero_A20','zero_Q0','off_grid','outside'))
def test_first_event_requires_exact_own_inputs(which):
    ctx=fake();b=ctx['AFLT']['standard']
    if which=='missing_previous':ctx['AFLT']['standard']=b.drop(index=0)
    elif which=='zero_previous':b.loc[0,'volume']=0.
    elif which=='zero_current':b.loc[1,'volume']=0.
    elif which=='not_ready':b.loc[1,'R3']=np.nan
    elif which=='zero_A20':b.loc[1,'A20']=0.
    elif which=='zero_Q0':b.loc[1,'Q0']=0.
    elif which=='off_grid':b.loc[1,'vremya']+=pd.Timedelta(minutes=1)
    else:b.loc[1,'close']=91.
    _,audit,_=scan(ctx);assert not audit.ticker.eq('AFLT').any()


@pytest.mark.parametrize('offset,exists',((-1,True),(0,True),(1,False)))
def test_day_neighbour_changes_only_volume(offset,exists):
    _,audit,_=scan(offset=offset);assert audit.ticker.eq('AFLT').any()==exists


def test_peers_do_not_require_common_own_A20_Q0():
    ctx=fake()
    for t in TICKERS[1:]:ctx[t]['standard'].loc[:,['A20','Q0']]=0.
    events,audit,_=scan(ctx);assert row(audit)['status']=='recovery' and (events.ticker=='AFLT').any()


@pytest.mark.parametrize('which,expected',(('early','waiting'),('deadline','expired'),('damage_close','waiting'),('damage_open','expired')))
def test_wait_calendar_expiry_without_final_bar(which,expected):
    ctx=fake()
    for c in ctx.values():c['standard']=c['standard'].iloc[:2]
    horizon=DAY+pd.Timedelta(minutes=1059 if which=='early' else 1060)
    error=(horizon,0 if which=='damage_close' else 1,'AFLT',0,'close') if which.startswith('damage') else None
    _,audit,_=scan(ctx,horizon=horizon,error=error);assert row(audit)['status']==expected


def test_last_bar_success_precedes_expiry():
    ctx=fake()
    for c in ctx.values():
        b=c['standard'];b.loc[2,'vremya']=DAY+pd.Timedelta(minutes=1050);c['standard']=b.iloc[:3]
    events,audit,_=scan(ctx);assert row(audit)['status']=='recovery' and events.loc[events.ticker=='AFLT','signal_time'].iloc[0]==DAY+pd.Timedelta(minutes=1060)


@pytest.mark.parametrize('mode',('CENTRE','REVERSE','NEUTRAL'))
def test_exact_pair_priority_and_no_refill(mode):
    a,b,c=TICKERS[:3];available={t:dict(bar=17) for t in (a,b,c)};past=DAY-pd.Timedelta(days=1)
    history={(a,b):[(past,-1,-2)],(a,c):[(past,-3,-1)],(b,c):[(past,-4,-1)]}
    losers,rows=conflicts(available,DAY,history,mode);assert len(rows)==3
    for r in rows:
        z=json.loads(r['detail']);assert z['day']==past.strftime('%Y-%m-%d') and z['winner'] in (r['ticker'],z['other'])
    if mode=='CENTRE':assert losers=={a,b}
    if mode=='REVERSE':assert losers=={a,c}


@pytest.mark.parametrize('latest',((0,-2),(-2,0),(-2,-2),(1,-2)))
def test_pair_latest_observation_no_search_back_to_loss(latest):
    a,b=TICKERS[:2];history={(a,b):[(DAY-pd.Timedelta(days=2),-1,-3),(DAY-pd.Timedelta(days=1),*latest),(DAY,-1,-5)]}
    losers,rows=conflicts({a:dict(bar=0),b:dict(bar=0)},DAY,history,'CENTRE');assert not losers
    z=json.loads(rows[0]['detail']);assert (z['left'],z['right'])==latest and z['winner']==''


def actor_source(prices=(150.,149.,160.),day_kind=False):
    raw={};events=[];first={};data={}
    dates=pd.bdate_range(DAY,periods=5);daily_prices=(prices[0],prices[0],prices[1],prices[1],prices[2])
    for t in TICKERS:
        rows=[]
        for d,c in zip(dates,daily_prices):
            for minute in (630,1060,1070,1100,1140):
                price=100. if minute==630 else c if minute in (1060,1070) else 150.
                rows.append(dict(vremya=d+pd.Timedelta(minutes=minute),open=price,close=price,high=price+1,low=price-1,volume=100.,div=0.,zapret_div=False))
        b=raw[t]=pd.DataFrame(rows);data[t]=dict(at={},cols={},times=pd.DatetimeIndex([]))
        if t=='AFLT':
            for i,d in enumerate(dates):
                if i%2:continue
                events.append(dict(ticker=t,source_id=str(i),strategy='S5',bar=i*5+1,signal_start=d+pd.Timedelta(minutes=1060),signal_time=d+pd.Timedelta(minutes=1070),signal_date=d,admission_ready=True,Q0=100.,L_star=100.,reason='ready'))
    cache=SimpleNamespace(raw=raw,error=None,day=data)
    source=dict(events=pd.DataFrame(events,columns=EVENT),audit=pd.DataFrame(columns=AUDIT),_first=first)
    return cache,source,dates[-1]+pd.Timedelta(hours=20)


@pytest.mark.parametrize('close,selected',((149.,False),(150.,True),(151.,True)))
@pytest.mark.parametrize('name',('C128:S5-1','C128:LOSS-S5'))
def test_loss_warning_price_equality_and_single_consumption(close,selected,name):
    cache,source,horizon=actor_source((150.,close,160.));_,tables=execute(cache,source,name,horizon,{})
    d=tables['decisions'];assert bool(d.iloc[1].selected)==(selected and name!='C128:LOSS-S5')
    a=tables['audit'];assert json.loads(a.iloc[1].detail)['sale']==5
    if not d.iloc[1].selected:assert d.iloc[2].selected and json.loads(a.iloc[2].detail)['sale']==-1


def test_consumed_warning_does_not_return_after_div_cancellation():
    cache,source,horizon=actor_source((150.,160.,160.));cache.raw['AFLT'].loc[13,'zapret_div']=True
    _,tables=execute(cache,source,'C128:S5-1',horizon,{})
    assert list(tables['orders'].status)==['filled','div','filled'] and json.loads(tables['audit'].iloc[2].detail)['sale']==-1


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(m):
    value=dict(m);value['bary']={t:b.copy(deep=True) for t,b in m['bary'].items()};return value


def tables(role,m,name='C128:S5-1',**options):return role.central_result(m,name,**options)['views']['primary']['tables']


@pytest.mark.parametrize('name',OWN.PAIRS)
@pytest.mark.parametrize('damaged',(False,True))
def test_missing_reference_no_hidden_execution(market,name,damaged,monkeypatch):
    m=changed(market)
    if damaged:m['bary']['AFLT'].loc[0,'open']=np.nan
    def forbidden(*args,**kwargs):raise AssertionError('Attempted hidden source / REF calculation')
    monkeypatch.setattr(OWN.SourceCache,'source',forbidden)
    with pytest.raises(ValueError,match='Missing completed REF'):OWN.central_result(m,name)


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_reference_exact_to_frozen118(market,strategy):
    import c118_independent_pipeline as REF
    before=tables(OWN,market,'C128:REF118-'+strategy);after=tables(REF,market,'C118:'+strategy+'-1')
    for key in ('crossings','evening','events','positions','dni','trades','rate','best5_selected','best5_ranking','best5_reduced_days'):
        pd.testing.assert_frame_equal(before[key],after[key],check_dtype=False)
    assert 'audit' not in before
    if strategy=='S5':
        assert before['prior'].equals(prior(market,before));assert before['prior'].value.map(lambda x:type(x) is str and str(int(x))==x).all()


@pytest.mark.parametrize('offset',([0],True,.0,2))
def test_invalid_offset(market,offset):
    with pytest.raises(ValueError):OWN.central_result(market,'C128:S5-1',offset=offset)


@pytest.mark.parametrize('which',('missing','empty','year_subset','year_float','diagnostic_offset','cache_changed'))
def test_metadata_and_cache_guards(market,which):
    m=changed(market);options={}
    if which=='missing':m.pop('dni')
    elif which=='empty':m['dni']=pd.DatetimeIndex([])
    elif which=='year_subset':options['years']=[2021]
    elif which=='year_float':options['years']=[float(y) for y in range(2015,2022)]
    elif which=='diagnostic_offset':options['offset']=1
    else:
        cache=OWN.SourceCache();tables(OWN,m,'C128:REF118-S5',cache=cache);m['bary']['AFLT'].loc[0,'volume']+=1;options['cache']=cache
    with pytest.raises(ValueError):tables(OWN,m,'C128:LOSS-S5',**options)


def day_actor(opens=(660,670,680,1080),first_free=True):
    cache,source,_=actor_source();events=source['events'].iloc[:1].copy();e=events.iloc[0].copy()
    e['strategy']='S6';e['reason']='day';e['signal_start']=DAY+pd.Timedelta(minutes=660);e['signal_time']=DAY+pd.Timedelta(minutes=670);e['bar']=0
    for t in TICKERS:
        cache.raw[t]=pd.DataFrame(dict(vremya=[DAY+pd.Timedelta(minutes=m) for m in opens],open=100.,close=105.,high=106.,low=99.,volume=100.,div=0.,zapret_div=False))
        times=pd.DatetimeIndex(cache.raw[t].vremya);cache.day[t]=dict(times=times,at={s:i for i,s in enumerate(times)},cols=dict(close=np.full(len(times),105.),Wstd=np.full(len(times),100.)))
    source=dict(events=pd.DataFrame([e],columns=EVENT),audit=pd.DataFrame(columns=AUDIT),_first={('AFLT',DAY):e['signal_time']})
    return cache,source,DAY+pd.Timedelta(hours=20)


@pytest.mark.parametrize('which,expected',(('normal','vwap'),('late','cap'),('offgrid','vwap'),('zero','vwap')))
def test_day_exit_start_and_late_cap_priority(which,expected):
    opens=(660,670,680,1080) if which in ('normal','zero') else (660,670,1090) if which=='late' else (660,675,690,700,1080)
    cache,source,horizon=day_actor(opens)
    if which=='zero':cache.raw['AFLT'].loc[1,'volume']=0.
    _,out=execute(cache,source,'C128:S6-1',horizon,{})
    fills=out['ledger'];assert list(fills.reason)==['entry',expected]
    expected_minute=680 if which in ('normal','zero') else 1090 if which=='late' else 690
    assert fills.iloc[-1].timestamp==DAY+pd.Timedelta(minutes=expected_minute)


@pytest.mark.parametrize('which,expected',(('right','pending'),('expiry','expired'),('div','div'),('gap_zero','filled')))
def test_day_order_unknown_fill_deadline_div_gap(which,expected):
    opens=(660,) if which=='right' else (660,1070) if which=='expiry' else (660,675,1080)
    cache,source,horizon=day_actor(opens)
    if which=='right':horizon=DAY+pd.Timedelta(minutes=670)
    if which=='div':cache.raw['AFLT'].loc[1,'zapret_div']=True
    if which=='gap_zero':cache.raw['AFLT'].loc[1,['volume','open']]=[0.,200.]
    _,out=execute(cache,source,'C128:S6-1',horizon,{})
    assert out['orders'].iloc[0].status==expected
    if which=='gap_zero':assert out['ledger'].iloc[0].price==200.


@pytest.fixture(scope='module',params=(False,True))
def both_archive(request):
    from tempfile import TemporaryDirectory
    from c128_generated import markets,synthetic_provenance
    from c128_reproduce import operations
    from c128_stage import run_stage
    from c128_compare import compare_saved
    import c128_pipeline as AUTHOR
    cash=request.param;full,standard,original,_=markets(cash=cash)
    with TemporaryDirectory(prefix='c128_both_') as folder:
        outputs={role:Path(folder)/role for role in ('author','independent')}
        for role,module in (('author',AUTHOR),('independent',OWN)):
            result=run_stage(outputs[role],module.callbacks(full,standard,original,operations()),synthetic_provenance(full),role=role,scorer=module.score_result)
            for name in OWN.CENTRES:
                metrics=result[name]['primary'];assert len(metrics['years'])==7
                assert metrics['vhodov']==0 if cash else metrics['vhodov']>0
        compared=compare_saved(outputs['author'],outputs['independent'])
        assert (compared['money_views'],compared['position_arrays'])==(18,306)
        yield outputs,compared,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive;assert (compared['money_views'],compared['position_arrays'])==(18,306)
    print('C128_BOTH_CASH_PASS' if cash else 'C128_BOTH_POSITIVE_PASS',flush=True)


def manifest(out,name='C128:S5-1'):
    e=next(json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines() if json.loads(s).get('status')=='SUCCESS' and json.loads(s).get('name')==name)
    return out/e['manifest']


def loaded(out,name='C128:S5-1'):
    view=json.loads(manifest(out,name).read_text())['views']['primary']
    return {k:pd.read_parquet(out/r['path']) for k,r in view['artifacts'].items()},view['metadata']


@pytest.mark.parametrize('which',('positions','crossings','evening','events','decisions','orders','ledger','audit'))
def test_saved_corruptions_no_strategy_repeat(both_archive,which):
    import shutil
    from tempfile import TemporaryDirectory
    from c128_saved import verify_artifacts
    outputs,_,_=both_archive
    with TemporaryDirectory(prefix='c128_corrupt_') as folder:
        target=Path(folder)/'broken';shutil.copytree(outputs['independent'],target)
        record=json.loads(manifest(target).read_text())['views']['primary']['artifacts'][which];path=target/record['path'];f=pd.read_parquet(path)
        if len(f):f=f.drop(index=len(f)//2)
        else:f['foreign']=[]
        f.to_parquet(path,index=False)
        with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('warning','day_group','pair','prior','selected','fee','order','source_level','position'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c128_saved_policy import verify_policy
    from c114_saved_policy import verify_source
    outputs,_,cash=both_archive
    name='C128:S6-1' if which=='day_group' else 'C128:S5-2' if which=='pair' else 'C128:REF118-S5' if which=='prior' else 'C128:S5-1'
    items,meta=loaded(outputs['independent'],name);reference,_=loaded(outputs['independent'],'C128:REF118-S5')
    prior_data={'S5':reference['prior'].copy(deep=True)}
    if cash:
        if which=='prior':items['prior']=pd.DataFrame([dict(ticker='AFLT',den=DAY,value='1')])
        elif which in ('warning','day_group','pair'):items['audit']=pd.DataFrame([dict(ticker='AFLT',bar=0,kind='memory',detail=encoded(dict(sale=123)))])
        elif which=='selected':items['decisions']=pd.DataFrame([dict(ticker='AFLT',source_id='forged',bar=0,decision_time=DAY,action='source',selected=True,reason='selected')])
        elif which=='fee':items['ledger']=pd.DataFrame([dict(ticker='AFLT',bar=0,timestamp=DAY,old_x=0.,x=1.,delta_x=1.,fee=.001,price=100.,source_id='forged',reason='entry',cap=DAY)])
        elif which=='order':items['orders']=pd.DataFrame([dict(ticker='AFLT',source_id='forged',bar=0,status='filled',open_bar=0)])
        elif which=='source_level':items['source_native'].loc[items['source_native'].R3.first_valid_index(),'R3']+=.01
        else:items['positions'].loc[0,'position']=.5
    elif which=='warning':items['audit'].loc[0,'detail']=encoded(dict(sale=100000))
    elif which=='day_group':
        z=json.loads(items['audit'].iloc[0].detail);z['group']=[];items['audit'].loc[0,'detail']=encoded(z)
    elif which=='pair':
        z=json.loads(items['audit'].iloc[0].detail);z['left']+=1;items['audit'].loc[0,'detail']=encoded(z)
    elif which=='prior':items['prior'].loc[0,'value']=str(int(items['prior'].loc[0,'value'])+1)
    elif which=='selected':items['decisions'].loc[0,'selected']=not bool(items['decisions'].loc[0,'selected'])
    elif which=='fee':items['ledger'].loc[0,'fee']+=.00001
    elif which=='order':items['orders'].loc[0,'status']='pending'
    elif which=='source_level':items['source_native'].loc[items['source_native'].R3.first_valid_index(),'R3']+=.01
    else:items['positions'].loc[0,'position']=.5
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verified=verify_source(items,meta,OWN.definition(name));verify_policy(items,meta,verified,name,'primary',prior=prior_data)


@pytest.mark.parametrize('name',('C128:S5-1','C128:S5-2','C128:S6-1'))
@pytest.mark.parametrize('field,minute',(('open',1100),('high',1100),('close',1060)))
def test_late_damage_keeps_available_fills(market,name,field,minute):
    m=changed(market);d=next(d for d,k in sorted(plan().items()) if d.year==2015 and k==0);cache=OWN.SourceCache()
    if name in OWN.PAIRS:
        # An erroneous REF must never become an available completed reference.
        cache=OWN.SourceCache()
    b=m['bary']['AFLT'];at=d+pd.Timedelta(minutes=minute);b.loc[b.vremya==at,field]=np.nan
    with pytest.raises(ValueError) as err:OWN.central_result(m,name,cache=cache)
    partial=err.value.c128_partial;assert {'crossings','evening','events','decisions','orders','ledger'}.issubset(partial)
    if name in OWN.PAIRS:
        assert partial['ledger'].empty and cache.prior is None;return
    limit=at if field=='open' else at+pd.Timedelta(minutes=10)
    assert partial['ledger'].timestamp.lt(limit).all()
    if name=='C128:S5-1' and field=='high':assert ((partial['ledger'].ticker=='AFLT')&(partial['ledger'].timestamp==at)&(partial['ledger'].reason=='entry')).any()
    if field=='open':assert not ((partial['ledger'].ticker=='AFLT')&(partial['ledger'].timestamp==at)).any()


@pytest.mark.parametrize('name',('C128:S5-1','C128:S5-2','C128:S6-1'))
def test_future_edit_permutation_causal_prefix(market,name):
    m=changed(market)
    for b in m['bary'].values():b.loc[b.vremya.dt.year>=2021,['open','high','low','close']]*=2
    m['bary']=dict(reversed(list(m['bary'].items())))
    def run(value):
        c=OWN.SourceCache()
        if name in OWN.PAIRS:tables(OWN,value,'C128:REF118-S5',cache=c)
        return tables(OWN,value,name,cache=c)
    before,after=run(market),run(m)
    for key,time in (('events','signal_time'),('decisions','decision_time'),('ledger','timestamp')):
        early=lambda f:f.loc[f[time].dt.year<2021].reset_index(drop=True)
        pd.testing.assert_frame_equal(early(before[key]),early(after[key]),check_dtype=False)


def test_saved_only_no_controller_or_assembler(both_archive,monkeypatch):
    import c128_pipeline as AUTHOR,c128_orders,c128_independent_actor,c128_independent_day,c104_book,c107_independent_book
    from c128_saved import verify_artifacts
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recalculated strategy/money')
    for module,func in ((AUTHOR,'central_result'),(OWN,'central_result'),(OWN,'execute'),(OWN,'assemble'),(c128_independent_actor,'execute'),(c128_independent_day,'generate'),(c104_book,'assemble'),(c107_independent_book,'assemble')):monkeypatch.setattr(module,func,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==18


def test_singleton_role_rejected(both_archive):
    from c128_compare import compare_saved
    outputs,_,_=both_archive
    with pytest.raises(ValueError):compare_saved(outputs['author'],outputs['author'])
    with pytest.raises(ValueError):compare_saved(outputs['independent'],outputs['author'])


def test_warning_zero_profit_is_loss_after_fixed_fee():
    cache,source,horizon=actor_source((150.,160.,160.));cache.raw['AFLT'].loc[5,'open']=150.
    _,out=execute(cache,source,'C128:LOSS-S5',horizon,{})
    assert out['decisions'].iloc[1].reason=='loss'


def test_positive_trade_does_not_create_warning():
    cache,source,horizon=actor_source((150.,160.,160.));cache.raw['AFLT'].loc[5,'open']=160.
    _,out=execute(cache,source,'C128:LOSS-S5',horizon,{})
    assert out['decisions'].iloc[1].selected and json.loads(out['audit'].iloc[1].detail)['sale']==-1


def test_pair_cycle_excludes_every_loser_without_refill():
    a,b,c=TICKERS[:3];old=DAY-pd.Timedelta(days=1)
    history={(a,b):[(old,-1,-2)],(a,c):[(old,-2,-1)],(b,c):[(old,-1,-2)]}
    losers,_=conflicts({t:dict(bar=0) for t in (a,b,c)},DAY,history,'CENTRE');assert losers=={a,b,c}


def test_narrow_first_event_does_not_search_for_later_broad():
    ctx=fake()
    for t in TICKERS[1:]:ctx[t]['standard'].loc[1,'close']=110.
    events,audit,_=scan(ctx);assert row(audit)['status']=='narrow' and not events.ticker.eq('AFLT').any()


def test_unoccupied_at_recovery_cannot_override_first_time_occupancy():
    cache,source,horizon=day_actor();e=source['events'].iloc[0].copy()
    first=e.signal_time;later=e.copy();later['signal_start']+=pd.Timedelta(minutes=10);later['signal_time']+=pd.Timedelta(minutes=10);later['bar']=1
    source['events']=pd.DataFrame([later],columns=EVENT)
    # Add a prior evening campaign whose cap executes on the original first close.
    previous=DAY-pd.Timedelta(days=3);old=e.copy();old['reason']='ready';old['strategy']='S6';old['signal_date']=previous
    old['signal_start']=previous+pd.Timedelta(minutes=1060);old['signal_time']=previous+pd.Timedelta(minutes=1070);old['source_id']='old';old['bar']=0
    for t,b in cache.raw.items():
        r=b.iloc[0].copy();r['vremya']=previous+pd.Timedelta(minutes=1100);cache.raw[t]=pd.concat([pd.DataFrame([r]),b],ignore_index=True)
    source['events']=pd.concat([pd.DataFrame([old]),source['events']],ignore_index=True)
    # The first time is before cap, and recovery is after cap: availability must stay false.
    source['_first']={('AFLT',DAY):DAY+pd.Timedelta(minutes=600)}
    _,out=execute(cache,source,'C128:S6-1',horizon,{})
    assert out['decisions'].iloc[-1].reason=='occupied_or_closed_day'


@pytest.mark.parametrize('which',('decisions','ledger','orders','positions','source_native'))
@pytest.mark.parametrize('role',('author','independent'))
def test_extra_columns_rejected(both_archive,which,role):
    from c128_saved_policy import verify_policy
    from c114_saved_policy import verify_source
    outputs,_,_=both_archive;items,meta=loaded(outputs[role]);items[which]['foreign']=1
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verified=verify_source(items,meta,'S5');verify_policy(items,meta,verified,'C128:S5-1','primary')


@pytest.mark.parametrize('role',('author','independent'))
def test_error_stage_attempt_partials(market,role):
    from tempfile import TemporaryDirectory
    from c128_stage import guarded
    from c128_store import RunStore
    from c128_generated import synthetic_provenance
    from c104_artifacts import file_sha
    import c128_pipeline as AUTHOR
    module=OWN if role=='independent' else AUTHOR;m=changed(market)
    day=next(d for d,k in sorted(plan().items()) if d.year==2015 and k==0)
    m['bary']['AFLT'].loc[m['bary']['AFLT'].vremya==day+pd.Timedelta(minutes=1120),'high']=np.nan
    with TemporaryDirectory(prefix='c128_error_') as folder:
        name='C128:S5-1';store=RunStore(Path(folder)/role,dict(synthetic_provenance(market),role=role))
        with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:module.central_result(m,name),name,store))
        events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
        starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
        assert len(starts)==len(errors)==len(partials)==1
        partial=json.loads((store.root/partials[0]['manifest']).read_text());assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
        assert {'crossings','evening','events','decisions','orders','ledger','audit'}.issubset(partial['artifacts'])
        assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
        for record in partial['artifacts'].values():assert file_sha(store.root/record['path'])==record['sha256']
        assert not(store.root/'completion.json').exists()


@pytest.mark.parametrize('name',('C128:LOSS-S5','C128:S5-2'))
def test_audit_integer_roundtrip(name):
    from io import BytesIO
    cache,source,horizon=actor_source()
    if name in OWN.PAIRS:
        event=source['events'].iloc[0].to_dict();source['events']=pd.DataFrame([dict(event,ticker=t,source_id=t) for t in TICKERS],columns=EVENT)
    _,out=execute(cache,source,name,horizon,{})
    assert len(out['audit'])>0 and str(out['audit'].bar.dtype)=='int64'
    for frame in out.values():
        data=BytesIO();frame.to_parquet(data,index=False);data.seek(0);pd.testing.assert_frame_equal(frame,pd.read_parquet(data))


def test_all_primary_tables_lossless_roundtrip(market):
    from io import BytesIO
    cache=OWN.SourceCache()
    for name in OWN.DIAGNOSTICS+OWN.CENTRES:
        for key,frame in tables(OWN,market,name,cache=cache).items():
            data=BytesIO();frame.to_parquet(data,index=False);data.seek(0)
            pd.testing.assert_frame_equal(frame,pd.read_parquet(data),obj=name+'/'+key)


def test_day_only_events_lossless_roundtrip(market,monkeypatch):
    from io import BytesIO
    def no_evening(*args,**kwargs):
        return dict(crossings=pd.DataFrame(columns=OWN.CROSSINGS),evening=pd.DataFrame(columns=OWN.EVENING),events=pd.DataFrame(columns=EVENT))
    monkeypatch.setattr(OWN,'evening',no_evening)
    source=OWN.SourceCache().source(market,'C128:S6-1',0,max(b.vremya.max() for b in market['bary'].values())+pd.Timedelta(minutes=10))
    frame=source['events'];assert len(frame)>0 and str(frame.bar.dtype)=='int64' and frame.reason.eq('day').all()
    data=BytesIO();frame.to_parquet(data,index=False);data.seek(0);pd.testing.assert_frame_equal(frame,pd.read_parquet(data))
