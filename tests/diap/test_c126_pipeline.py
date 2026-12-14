"""Independent exact C126 age/price/group rights, full generated books and saved audit."""
from pathlib import Path
from fractions import Fraction
import sys,json,copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c126_independent_pipeline as OWN
import c126_pipeline as AUTHOR
import c126_events as AE
from c126_independent_data import prepare,daily
from c126_independent_source import generate
from c126_independent_fixtures import markets,TICKERS,plan
from c118_independent_source import CROSSINGS
ROLES=(OWN,AUTHOR)
R,P,U,D=pd.bdate_range('2015-01-05',periods=4)
DAY=R


def fake(kind):
    ctx={};cross=[]
    for t in TICKERS:
        rows=[]
        for day in (R,P,U,D):
            c=102. if day==P and kind==1 else 98. if day==P and kind==2 else 101. if day==U and kind in (1,2) else 101.5 if day==D and kind==1 else 102. if day==D and kind==2 else 99. if day==U else 100.
            if kind==2 and day==U:c=100.
            if kind==3 and t in ('ALRS','HYDR') and day==U:c=101.
            for minute in (660,670,1050,1060,1070):
                rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=c,close=c,high=c+1.,low=c-1.,volume=1000.,bar=len(rows),den=day,
                    R3=100.,Wstd=90.,A14=10.,A20=10.,Q0=100.,Vbar20=1.,native_history=30,source_ready=True,std_volume=10000.))
        f=pd.DataFrame(rows);f['decision_time']=f.vremya+pd.Timedelta(minutes=10)
        ctx[t]=dict(bars=f.copy(),standard=f.copy(),days=pd.DataFrame(dict(A20=10.,Q0=100.),index=pd.DatetimeIndex([R,P,U,D])))
        if (kind in (1,2) and t=='AFLT') or (kind==3 and t in ('ALRS','HYDR')):
            cross.append(dict(ticker=t,bar=5,direction=-1 if kind==2 else 1,level=100.,typical=100.,weight=2.,ready=True,volume_ok=True,qualified=True))
    return ctx,pd.DataFrame(cross,columns=CROSSINGS)


def pair(ctx,cross,kind=1,mode='CENTRE',offset=0,day=D):
    name=f'C126:S5-{kind}' if mode=='CENTRE' else f'C126:{mode}-S5'
    data=prepare(ctx);sums=daily(data,cross);out=generate(data,sums,cross,name,'S5',kind,mode,offset,None)
    tapes={t:AE.Tape(c['standard'],cross.loc[cross.ticker==t],{d:(r.A20,r.Q0) for d,r in zip(c['days'].index,c['days'].itertuples())}) for t,c in ctx.items()}
    expected=[];events=[]
    for t,tape in tapes.items():
        for i in range(len(tape.days)):
            row,event=AE.row(tapes,t,i,name,offset);expected.append(row)
            if event:events.append(event)
    pd.testing.assert_frame_equal(out['evening'],pd.DataFrame(expected,columns=out['evening'].columns),check_dtype=False)
    pd.testing.assert_frame_equal(out['events'],pd.DataFrame(events,columns=out['events'].columns),check_dtype=False)
    return out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==day)].iloc[0],out


def cell(ctx,t,day,minute=1060):
    b=ctx[t]['standard'];return (b.den==day)&((b.vremya.dt.hour*60+b.vremya.dt.minute)==minute)


@pytest.mark.parametrize('kind',(1,2,3))
def test_exact_known_extra_rights(kind):
    ctx,cross=fake(kind);row,out=pair(ctx,cross,kind);assert row.reason=='extra' and row.admitted
    assert json.loads(row.stats)['s']==P.strftime('%Y-%m-%d')
    assert out['events'].source_id.str.startswith('C126|S5|').all()


@pytest.mark.parametrize('kind,mode',((1,'AGE'),(1,'PRICEUP'),(1,'OLDUP'),(2,'SELL'),(2,'PRICEDOWN'),(2,'OLDDOWN'),(3,'LAG'),(3,'OLDLAG')))
def test_price_and_age_diagnostics(kind,mode):
    ctx,cross=fake(kind);row,_=pair(ctx,cross,kind,mode)
    assert row.reason==('sign' if mode in ('OLDUP','OLDDOWN') else 'group' if mode=='OLDLAG' else 'price' if mode in ('PRICEUP','PRICEDOWN') else 'extra')
    if mode.startswith('OLD'):assert json.loads(row.stats)['s']==R.strftime('%Y-%m-%d')


@pytest.mark.parametrize('kind',(1,2))
@pytest.mark.parametrize('which',('equal','below','rounding'))
def test_exact_anchor_versus_rounded_publication(kind,which):
    ctx,cross=fake(kind);eps=np.nextafter(1.,2.);cross.loc[0,['typical','weight']]=[1.,1.]
    second=cross.iloc[0].copy();second['bar']=6;second['typical']=eps;second['weight']=3.;cross=pd.concat([cross,pd.DataFrame([second])],ignore_index=True)
    anchor=(Fraction(1)+3*Fraction(eps))/4
    bound=float(anchor) if which=='rounding' else 1. if which=='below' else 100.
    if which=='equal':cross.loc[:,'typical']=100.;anchor=Fraction(100)
    ctx['AFLT']['standard'].loc[cell(ctx,'AFLT',U),'close']=bound;ctx['AFLT']['standard'].loc[cell(ctx,'AFLT',D),'close']=200.
    row,out=pair(ctx,cross,kind);assert Fraction(json.loads(row.stats)['anchor'])==anchor
    expected=(kind==1 and which=='rounding') or (kind==2 and which!='rounding')
    assert row.admitted==expected
    if kind==1 and which=='rounding':assert out['events'].iloc[-1].L_star==bound


@pytest.mark.parametrize('current',('base','sell','compensated','none'))
def test_daily_base_priority_and_two_zero_causes(current):
    ctx,cross=fake(1)
    if current!='none':
        r=cross.iloc[0].copy();r['bar']=15;r['direction']=-1 if current=='sell' else 1
        cross=pd.concat([cross,pd.DataFrame([r])],ignore_index=True)
        if current=='compensated':
            r=r.copy();r['bar']=16;r['direction']=-1;cross=pd.concat([cross,pd.DataFrame([r])],ignore_index=True)
    row,_=pair(ctx,cross);assert row.reason==('base' if current=='base' else 'sell' if current=='sell' else 'extra')
    z=json.loads(row.stats);assert z['n']==(0 if current=='none' else 2 if current=='compensated' else 1)
    if current in ('none','compensated'):assert z['A']=='0'


@pytest.mark.parametrize('which,reason',(('missing','missing'),('zero','zero'),('history','history'),('unready','unready'),('sign','sign')))
def test_source_reason_priority(which,reason):
    ctx,cross=fake(1);b=ctx['AFLT']['standard']
    if which=='missing':ctx['AFLT']['standard']=b.loc[~cell(ctx,'AFLT',D)].copy()
    elif which=='zero':b.loc[cell(ctx,'AFLT',D),'volume']=0.
    elif which=='history':ctx['AFLT']['standard']=b.loc[b.den!=R].copy()
    elif which=='unready':b.loc[b.den==U,'A20']=0.;ctx['AFLT']['days'].loc[U,'A20']=0.
    else:cross=cross.iloc[:0].copy()
    row,_=pair(ctx,cross);assert row.reason==reason
    if which in ('missing','zero'):assert row.stats==''
    elif which in ('history','unready'):assert set(json.loads(row.stats))=={'A','n'}


@pytest.mark.parametrize('which,reason',(('group','group'),('incomplete','incomplete'),('price','price'),('breadth','breadth')))
def test_fixed_group_incomplete_or_tie_never_drops_member(which,reason):
    ctx,cross=fake(3)
    if which=='group':cross=cross.loc[cross.ticker!='HYDR'].copy()
    elif which=='incomplete':ctx['HYDR']['standard'].loc[cell(ctx,'HYDR',U),'volume']=0.
    elif which=='price':ctx['AFLT']['standard'].loc[cell(ctx,'AFLT',U),'close']=101.
    else:ctx['HYDR']['standard'].loc[cell(ctx,'HYDR',U),'close']=100.
    row,_=pair(ctx,cross,3);assert row.reason==reason
    if which in ('price','breadth'):assert pair(ctx,cross,3,'LAG')[0].reason==('price' if which=='price' else 'extra')
    if which=='incomplete':assert pair(ctx,cross,3,'LAG')[0].reason=='incomplete'


@pytest.mark.parametrize('offset',(-1,1))
def test_neighbours_require_both_middle_original_and_alternative(offset):
    ctx,cross=fake(3);assert pair(ctx,cross,3,offset=offset)[0].reason=='extra'
    ctx['HYDR']['standard'].loc[cell(ctx,'HYDR',U,1060+10*offset),'volume']=0.
    assert pair(ctx,cross,3,offset=offset)[0].reason=='incomplete'
    ctx,cross=fake(3);ctx['AFLT']['standard'].loc[cell(ctx,'AFLT',U),'volume']=0.
    assert pair(ctx,cross,3,offset=offset)[0].reason=='unready'


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    out=dict(market);out['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return out


def tables(role,market,name='C126:S5-1',**options):return role.central_result(market,name,**options)['views']['primary']['tables']


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c126_generated import markets,synthetic_provenance
    from c126_reproduce import operations
    from c126_stage import run_stage
    from c126_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c126_both_'+str(cash));full,standard,original,_=markets(cash=cash);outputs={}
    for role,module in (('author',AUTHOR),('independent',OWN)):
        outputs[role]=out/role;result=run_stage(outputs[role],module.callbacks(full,standard,original,operations()),synthetic_provenance(full),role=role,scorer=module.score_result)
        for name in OWN.CENTRES:
            metrics=result[name]['primary'];assert len(metrics['years'])==7
            if cash:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    comparison=compare_saved(outputs['author'],outputs['independent'])
    assert comparison['money_views']==32 and comparison['position_arrays']==544
    return outputs,comparison,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive;assert compared['money_views']==32 and compared['position_arrays']==544
    print('C126_BOTH_CASH_PASS' if cash else 'C126_BOTH_POSITIVE_PASS',flush=True)


def primary(out,name='C126:S5-1'):
    event=next(json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines() if json.loads(s).get('status')=='SUCCESS' and json.loads(s).get('name')==name)
    return out/event['manifest']


def loaded(out,name='C126:S5-1'):
    view=json.loads(primary(out,name).read_text())['views']['primary']
    return {k:pd.read_parquet(out/r['path']) for k,r in view['artifacts'].items()},view['metadata']


@pytest.mark.parametrize('which',('positions','crossings','evening','events','decisions','orders','ledger'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c126_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    record=json.loads(primary(target).read_text())['views']['primary']['artifacts'][which];path=target/record['path'];f=pd.read_parquet(path)
    if len(f):f=f.drop(index=len(f)//2)
    else:f['foreign']=[]
    f.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('witness','decision_time','selected','order_status','fee','ledger_clock','source_level','position'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c126_saved_policy import verify_policy
    from c114_saved_policy import verify_source
    outputs,_,cash=both_archive;items,meta=loaded(outputs['independent']);raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    if cash:
        i=items['evening'].index[items['evening'].stats!=''][0];stats=json.loads(items['evening'].loc[i,'stats'])
        if which in ('witness','decision_time','selected','order_status'):stats['A']=str(Fraction(stats['A'])+1)
        elif which in ('fee','ledger_clock','source_level'):stats['n']+=1
        else:stats['foreign']=1
        items['evening'].loc[i,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'))
    elif which=='witness':
        i=items['evening'].index[items['evening'].reason=='extra'][0];stats=json.loads(items['evening'].loc[i,'stats']);stats['anchor']=str(Fraction(stats['anchor'])+1)
        items['evening'].loc[i,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'))
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='selected':items['decisions'].loc[0,'selected']=not bool(items['decisions'].loc[0,'selected'])
    elif which=='order_status':items['orders'].loc[0,'status']='pending'
    elif which=='fee':items['ledger'].loc[0,'fee']+=.00001
    elif which=='ledger_clock':items['ledger'].loc[0,'timestamp']+=pd.Timedelta(minutes=1)
    elif which=='source_level':items['source_native'].loc[items['source_native'].R3.first_valid_index(),'R3']+=.01
    else:items['positions'].loc[0,'position']=.5
    with pytest.raises((ValueError,AssertionError,KeyError)):
        checked=verify_source(items,meta,'S5');verify_policy(items,meta,checked,'C126:S5-1','primary')


def test_saved_only_no_controller_or_assembler(both_archive,monkeypatch):
    from c126_saved import verify_artifacts
    import c126_independent_source,c126_events,c116_orders,c116_independent_execution,c118_sides,c118_independent_source,c104_book,c107_independent_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed financial strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'execution'),(OWN,'execute'),(AUTHOR,'evaluate'),(OWN,'generate'),(OWN,'crossings'),(OWN,'evening'),(AUTHOR,'assemble'),(OWN,'assemble'),(c126_events,'evaluate'),(c126_independent_source,'generate'),(c116_orders,'execution'),(c116_independent_execution,'execute'),(c118_sides,'evaluate'),(c118_independent_source,'crossings'),(c118_independent_source,'evening'),(c104_book,'assemble'),(c107_independent_book,'assemble')):monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==32






def retime(ctx,new):
    mapping=dict(zip((R,P,U,D),new))
    for c in ctx.values():
        for key in ('bars','standard'):
            b=c[key];b['vremya']=[mapping[x.normalize()]+(x-x.normalize()) for x in b.vremya];b['den']=b.vremya.dt.normalize();b['decision_time']=b.vremya+pd.Timedelta(minutes=10)
        c['days'].index=pd.DatetimeIndex([mapping[x] for x in c['days'].index])
    return ctx


@pytest.mark.parametrize('which',('warm_r','fresh_r'))
def test_fully_ready_2014_2015_right_reset(which):
    ctx,cross=fake(1)
    dates=pd.bdate_range('2014-12-31' if which=='warm_r' else '2015-01-01',periods=4)
    ctx=retime(ctx,dates);data=prepare(ctx)
    assert all(data['AFLT']['ready']['S5'])
    row,_=pair(ctx,cross,day=dates[-1]);assert row.reason==('history' if which=='warm_r' else 'extra')
    assert pair(ctx,cross,day=dates[1])[0].reason=='base'


@pytest.mark.parametrize('gap',(4,5))
def test_calendar_gap_includes_four_excludes_five(gap):
    ctx,cross=fake(1);p=pd.Timestamp('2015-01-02');u=p+pd.Timedelta(days=gap)
    ctx=retime(ctx,[pd.Timestamp('2015-01-01'),p,u,u+pd.Timedelta(days=1)])
    row,_=pair(ctx,cross,day=u+pd.Timedelta(days=1));assert row.reason==('extra' if gap==4 else 'calendar')


def test_exact_tiny_surplus_never_becomes_zero_compensation():
    ctx,cross=fake(1);rows=[]
    for bar,sign,volume in ((15,1,2.**900),(16,1,2.**-1000),(17,-1,2.**900)):
        r=cross.iloc[0].copy();r['bar']=bar;r['direction']=sign;r['weight']=volume;rows.append(r)
    cross=pd.concat([cross,pd.DataFrame(rows)],ignore_index=True);row,_=pair(ctx,cross)
    stats=json.loads(row.stats);assert row.reason=='base' and Fraction(stats['A'])==Fraction(2.**-1000) and stats['n']==3
    assert Fraction(stats['A']).denominator.bit_length()==1001


def test_group_d_data_unused_and_extra_peer_date_does_not_change_cohort():
    ctx,cross=fake(3)
    ctx['HYDR']['standard']=ctx['HYDR']['standard'].loc[ctx['HYDR']['standard'].den!=D].copy()
    assert pair(ctx,cross,3)[0].reason=='extra'
    ctx,cross=fake(3);dates=[pd.Timestamp(x) for x in ('2015-01-01','2015-01-02','2015-01-06','2015-01-07')];retime(ctx,dates)
    c=ctx['HYDR'];r=c['standard'].iloc[0].copy();r['vremya']=pd.Timestamp('2015-01-05 17:40');r['den']=r.vremya.normalize();r['decision_time']=r.vremya+pd.Timedelta(minutes=10)
    for key in ('bars','standard'):
        c[key]=pd.concat([c[key],pd.DataFrame([r])],ignore_index=True).sort_values('vremya').reset_index(drop=True);c[key]['bar']=range(len(c[key]))
    c['days'].loc[r.den]=[10.,100.]
    assert pair(ctx,cross,3,day=dates[-1])[0].reason=='extra'


@pytest.mark.parametrize('kind,mode',((1,'OLDUP'),(2,'OLDDOWN'),(3,'OLDLAG')))
def test_old_uses_earlier_source_without_p_direction_requirement(kind,mode):
    ctx,cross=fake(kind);cross['bar']=0
    if kind==3:
        # The source cohort is now on r; own r is zero even if own p is positive.
        z=cross.iloc[0].copy();z['ticker']='AFLT';z['bar']=5;cross=pd.concat([cross,pd.DataFrame([z])],ignore_index=True)
    row,_=pair(ctx,cross,kind,mode);assert row.reason=='extra' and json.loads(row.stats)['s']==R.strftime('%Y-%m-%d')


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('field,minute',(('open',1100),('high',1100),('close',1060)))
def test_late_damage_boundary_history(market,role,field,minute):
    value=changed(market);d=next(d for d,(phase,k) in sorted(plan().items()) if d.year==2015 and phase=='d' and k==1)
    b=value['bary']['AFLT'];at=d+pd.Timedelta(minutes=minute);b.loc[b.vremya==at,field]=float('nan')
    with pytest.raises(ValueError) as err:role.central_result(value,'C126:S5-1')
    partial=err.value.c126_partial;assert {'crossings','evening','events','decisions','orders','ledger'}.issubset(partial)
    limit=at if field=='open' else at+pd.Timedelta(minutes=10);assert partial['ledger'].timestamp.lt(limit).all()
    if field=='high':assert ((partial['ledger'].ticker=='AFLT')&(partial['ledger'].timestamp==at)&(partial['ledger'].reason=='entry')).any()
    if field=='open':assert not ((partial['ledger'].ticker=='AFLT')&(partial['ledger'].timestamp==at)).any()


@pytest.mark.parametrize('role',ROLES)
def test_cache_calendar_years_and_diagnostic_offset(role,market):
    cache=role.SourceCache();role.central_result(market,'C126:S5-1',cache=cache)
    value=changed(market);value['bary']['AFLT'].loc[0,'volume']+=1.
    with pytest.raises(ValueError):role.central_result(value,'C126:S5-1',cache=cache)
    for options in (dict(years=[2019,2020,2021]),dict(offset=1)):
        with pytest.raises(ValueError):role.central_result(market,'C126:AGE-S5',**options)
    for bad in (None,pd.DatetimeIndex([])):
        value=dict(market)
        if bad is None:value.pop('dni')
        else:value['dni']=bad
        with pytest.raises(ValueError):role.central_result(value,'C126:S5-1')


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',([0],True,.0,2))
def test_invalid_offset(role,market,offset):
    with pytest.raises(ValueError):role.central_result(market,'C126:S5-1',offset=offset)


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_reference_exact_to_frozen118(market,strategy):
    import c118_independent_pipeline as REF
    before=tables(OWN,market,'C126:REF118-'+strategy);after=REF.central_result(market,'C118:'+strategy+'-1')['views']['primary']['tables']
    for key in ('crossings','evening','events','positions','dni','trades','rate','best5_selected','best5_ranking','best5_reduced_days'):
        pd.testing.assert_frame_equal(before[key],after[key],check_dtype=False)


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c126_stage import guarded
    from c126_store import RunStore
    from c126_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);d=next(d for d,(phase,k) in sorted(plan().items()) if d.year==2015 and phase=='d' and k==1)
    b=value['bary']['AFLT'];b.loc[b.vremya==d+pd.Timedelta(minutes=1120),'high']=np.nan
    name='C126:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text());assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'crossings','evening','events','decisions','orders','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()


@pytest.mark.parametrize('role',ROLES)
def test_future_edit_and_ticker_permutation_preserve_earlier_evidence(market,role):
    value=changed(market)
    for b in value['bary'].values():b.loc[b.vremya.dt.year>=2021,['open','high','low','close']]*=2
    value['bary']=dict(reversed(list(value['bary'].items())))
    before=tables(role,market,'C126:S5-3');after=tables(role,value,'C126:S5-3')
    for key,time in (('events','signal_time'),('decisions','decision_time'),('ledger','timestamp')):
        early=lambda f:f.loc[f[time].dt.year<2021].sort_values(f.columns.tolist()).reset_index(drop=True)
        pd.testing.assert_frame_equal(early(before[key]),early(after[key]),check_dtype=False)


def test_genuine_base_extra_and_diagnostic_differences(both_archive):
    outputs,_,cash=both_archive
    for s in ('S5','S6'):
        for n,control,other in ((1,'AGE','PRICEUP'),(2,'SELL','PRICEDOWN'),(3,'LAG','OLDLAG')):
            a,_=loaded(outputs['independent'],f'C126:{s}-{n}');b,_=loaded(outputs['independent'],f'C126:{control}-{s}');c,_=loaded(outputs['independent'],f'C126:{other}-{s}')
            if cash:assert a['events'].empty and b['events'].empty and c['events'].empty
            else:
                assert {'base','extra'}<=set(a['evening'].reason) and a['ledger'].x.eq(1).any()
                assert len(b['events'])>len(a['events']) and len(a['events'])!=len(c['events'])


@pytest.mark.parametrize('which',('pending','expired','div','v0'))
def test_extra_signal_survives_unknown_fill_and_right_edge(which):
    from types import SimpleNamespace
    from c116_independent_execution import execute
    from c116_orders import execution
    ctx,cross=fake(1);_,source=pair(ctx,cross)
    for c in ctx.values():
        b=c['bars'].loc[c['bars'].vremya<=D+pd.Timedelta(minutes=1060)].copy();b['div']=0.;b['zapret_div']=False
        if which!='pending':
            r=b.iloc[-1].copy();r['vremya']=D+pd.Timedelta(minutes=1140 if which=='expired' else 1100);r['bar']=len(b);r['decision_time']=r.vremya+pd.Timedelta(minutes=10)
            r['open']=r['close']=80.;r['high']=81.;r['low']=79.;r['volume']=0. if which=='v0' else 1000.;r['zapret_div']=which=='div';b=pd.concat([b,pd.DataFrame([r])],ignore_index=True)
        c['bars']=b
    horizon=max(c['bars'].vremya.max() for c in ctx.values())+pd.Timedelta(minutes=10)
    cache=SimpleNamespace(contexts=ctx,raw={t:c['bars'] for t,c in ctx.items()},error=None)
    x,decisions,ledger,orders=execute(cache,copy.deepcopy(source),horizon);native=copy.deepcopy(source);y=execution(ctx,'S5',native,horizon)
    for t in x:assert np.array_equal(x[t],y[t])
    for a,b in ((decisions,native['decisions']),(ledger,native['ledger']),(orders,native['orders'])):pd.testing.assert_frame_equal(a,b,check_dtype=False)
    current=orders.loc[orders.source_id.str.contains(D.isoformat()[:10])]
    assert len(current)==1 and current.status.iloc[0]==('filled' if which=='v0' else which)
    if which=='v0':assert x['AFLT'][-1]==1 and len(ledger)==1 and ledger.fee.iloc[0]==.0005
    else:assert ledger.empty and not x['AFLT'].any()
