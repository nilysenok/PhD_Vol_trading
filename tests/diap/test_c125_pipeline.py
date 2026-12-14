"""Independent C125 two-date synthetic signal, archive and full-money verification."""
from pathlib import Path
from fractions import Fraction
import sys,json,copy,time
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c125_independent_pipeline as OWN
import c125_pipeline as AUTHOR
import c125_events as AE
from c125_independent_source import generate
from c125_independent_data import prepare
from c125_independent_fixtures import markets,TICKERS,plan
ROLES=(OWN,AUTHOR)
DAY=pd.Timestamp('2015-01-05');P=DAY+pd.Timedelta(days=1);D=P+pd.Timedelta(days=1)


def fake(kind):
    rows=[]
    for day in (DAY,P,D):
        for minute in list(range(600,750,10))+[1060,1080]:
            c=100.;v=1000.;lo=None
            if day==P and minute==1060:c=90. if kind==1 else 120. if kind==2 else 100.
            if day==D:
                c=(88. if minute==600 else 120. if minute==1060 else 100.) if kind==1 else (110. if minute==610 else 150. if minute==1060 else 130.) if kind==2 else (150. if minute==1060 else 90.)
                v=100. if kind==1 and minute<640 else 2000. if kind==3 and minute<630 else 1000.
                if kind==1 and minute==600:lo=85.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=c,close=c,high=c+1.,low=c-1. if lo is None else lo,volume=v,bar=len(rows),den=day,
                R3=110.,Wstd=100.,A14=10.,A20=10.,Q0=100.,Vbar20=100.,native_history=30,source_ready=True,std_volume=10000.))
    f=pd.DataFrame(rows);f['decision_time']=f.vremya+pd.Timedelta(minutes=10)
    days=pd.DataFrame(dict(A20=10.,Q0=100.),index=pd.DatetimeIndex([DAY,P,D]))
    return {t:dict(bars=f.copy(),standard=f.copy(),days=days.copy()) for t in TICKERS}


def subset(ctx,day,minute):return (ctx['standard'].den==day)&((ctx['standard'].vremya.dt.hour*60+ctx['standard'].vremya.dt.minute)==minute)


def pair(ctx,kind=1,offset=0,diagnostic=False,strategy='S5',day=D):
    tag=('RECLAIM','GAPUP','OPENFLOW')[kind-1]+'-'+strategy if diagnostic else strategy+'-'+str(kind)
    name='C125:'+tag
    a=AE.evaluate(ctx,name,offset,None);b=generate(ctx,prepare(ctx),name,strategy,kind,diagnostic,offset,None)
    for key in ('evening','events'):pd.testing.assert_frame_equal(a[key],b[key],check_dtype=False)
    row=b['evening'].loc[(b['evening'].ticker=='AFLT')&(b['evening'].day==day)].iloc[0]
    return row


@pytest.mark.parametrize('kind',(1,2,3))
@pytest.mark.parametrize('strategy',('S5','S6'))
def test_known_two_session_admissions(kind,strategy):
    row=pair(fake(kind),kind,strategy=strategy);assert row.reason=='accepted' and row.admitted
    assert json.loads(row.stats)['p']==P.strftime('%Y-%m-%d')


@pytest.mark.parametrize('kind',(1,2,3))
@pytest.mark.parametrize('case,reason',(('previous','previous'),('slot','slots'),('zero','slots'),('warm','warmup')))
def test_priority_previous_slots_and_readiness(kind,case,reason):
    ctx=fake(kind);b=ctx['AFLT']['standard']
    if case=='previous':ctx['AFLT']['standard']=b.loc[b.den==D].copy()
    elif case=='slot':ctx['AFLT']['standard']=b.loc[~subset(ctx['AFLT'],D,620)].copy()
    elif case=='zero':b.loc[subset(ctx['AFLT'],P,600),'volume']=0.
    else:
        b.loc[b.den==P,'A20']=0.;ctx['AFLT']['days'].loc[P,'A20']=0.
    row=pair(ctx,kind);assert row.reason==reason and row.stats=='' and not row.admitted


@pytest.mark.parametrize('case,reason',(('decline','decline'),('reclaim','reclaim'),('touch','touch'),('volume','volume'),('half_equal','volume')))
def test_reclaim_strict_conditions_and_ablation(case,reason):
    ctx=fake(1);b=ctx['AFLT']['standard']
    if case=='decline':b.loc[subset(ctx['AFLT'],P,1060),'close']=100.
    elif case=='reclaim':b.loc[subset(ctx['AFLT'],D,1060),'close']=100.
    elif case=='touch':b.loc[subset(ctx['AFLT'],D,600),'low']=90.
    else:b.loc[subset(ctx['AFLT'],D,600),'volume']=1500. if case=='half_equal' else 1501.
    row=pair(ctx,1);assert row.reason==reason
    stats=json.loads(row.stats);assert {'B','W','hit','sold','base'}<=set(stats)
    if case in ('touch','volume','half_equal'):assert pair(ctx,1,diagnostic=True).reason=='accepted'


@pytest.mark.parametrize('case,reason',(('leader','leader'),('gap','gap'),('growth','growth'),('touch','touch')))
def test_gap_close_equality_and_ablation(case,reason):
    ctx=fake(2);b=ctx['AFLT']['standard']
    if case=='leader':b.loc[subset(ctx['AFLT'],P,1060),'close']=110.
    elif case=='gap':b.loc[subset(ctx['AFLT'],D,600),'open']=120.
    elif case=='growth':b.loc[subset(ctx['AFLT'],D,1060),'close']=130.
    else:b.loc[subset(ctx['AFLT'],D,610),'close']=121.
    row=pair(ctx,2);assert row.reason==reason and 'hit' in json.loads(row.stats)
    if case=='touch':assert pair(ctx,2,diagnostic=True).reason=='accepted'


@pytest.mark.parametrize('case,reason',(('level','level'),('growth','growth'),('volume','volume'),('peers','peers'),('breadth','breadth')))
def test_flow_strict_values_and_breadth(case,reason):
    ctx=fake(3);b=ctx['AFLT']['standard']
    if case=='level':b.loc[subset(ctx['AFLT'],D,1060),'close']=110.
    elif case=='growth':b.loc[subset(ctx['AFLT'],D,600),'open']=150.
    elif case=='volume':b.loc[(b.den==D)&b.vremya.dt.minute.isin([0,10,20])&(b.vremya.dt.hour==10),'volume']=1000.
    elif case=='peers':
        for t in TICKERS[1:10]:ctx[t]['standard'].loc[subset(ctx[t],P,1060),'volume']=0.
    else:
        for t in TICKERS[1:10]:ctx[t]['standard'].loc[subset(ctx[t],D,600),'open']=101.
    row=pair(ctx,3);assert row.reason==reason
    if case=='breadth':assert pair(ctx,3,diagnostic=True).reason=='accepted'


@pytest.mark.parametrize('kind',(1,2,3))
@pytest.mark.parametrize('offset',(-1,1))
def test_neighbours_and_diagnostic_fixed_window(kind,offset):
    ctx=fake(kind);assert pair(ctx,kind,offset).reason=='accepted'
    if kind==2 and offset==-1:
        b=ctx['AFLT']['standard'];ctx['AFLT']['standard']=b.loc[~subset(ctx['AFLT'],D,710)].copy()
        assert pair(ctx,2,-1).reason=='accepted' and pair(ctx,2,diagnostic=True).reason=='slots'
    if kind==1 and offset==-1:
        b=ctx['AFLT']['standard'];ctx['AFLT']['standard']=b.loc[~subset(ctx['AFLT'],D,620)].copy()
        assert pair(ctx,1,-1).reason=='slots'


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    out=dict(market);out['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return out


def tables(role,market,name='C125:S5-1',**options):return role.central_result(market,name,**options)['views']['primary']['tables']


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c125_generated import markets,synthetic_provenance
    from c125_reproduce import operations
    from c125_stage import run_stage
    from c125_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c125_both_'+str(cash));full,standard,original,_=markets(cash=cash);outputs={}
    for role,module in (('author',AUTHOR),('independent',OWN)):
        outputs[role]=out/role;result=run_stage(outputs[role],module.callbacks(full,standard,original,operations()),synthetic_provenance(full),role=role,scorer=module.score_result)
        for name in OWN.CENTRES:
            metrics=result[name]['primary'];assert len(metrics['years'])==7
            if cash:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    comparison=compare_saved(outputs['author'],outputs['independent'])
    assert comparison['money_views']==22 and comparison['position_arrays']==374
    return outputs,comparison,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive;assert compared['money_views']==22 and compared['position_arrays']==374
    print('C125_BOTH_CASH_PASS' if cash else 'C125_BOTH_POSITIVE_PASS',flush=True)


def primary(out,name='C125:S5-1'):
    event=next(json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines() if json.loads(s).get('status')=='SUCCESS' and json.loads(s).get('name')==name)
    return out/event['manifest']


def loaded(out,name='C125:S5-1'):
    view=json.loads(primary(out,name).read_text())['views']['primary']
    return {k:pd.read_parquet(out/r['path']) for k,r in view['artifacts'].items()},view['metadata']


@pytest.mark.parametrize('which',('positions','evening','events','decisions','orders','ledger'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c125_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    record=json.loads(primary(target).read_text())['views']['primary']['artifacts'][which];path=target/record['path'];f=pd.read_parquet(path)
    if len(f):f=f.drop(index=len(f)//2)
    else:f['foreign']=[]
    f.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('witness','decision_time','selected','order_status','fee','ledger_clock','source_level','position'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c125_saved_policy import verify_policy
    from c114_saved_policy import verify_source
    outputs,_,cash=both_archive;items,meta=loaded(outputs['independent']);raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    if cash:
        i=items['evening'].index[items['evening'].stats!=''][0];stats=json.loads(items['evening'].loc[i,'stats'])
        field={'witness':'sold','decision_time':'p','selected':'F','order_status':'B','fee':'W','ledger_clock':'hit','source_level':'base','position':'foreign'}[which]
        if field in ('sold','base'):stats[field]=str(Fraction(stats[field])+1)
        elif field in ('F','B','W'):stats[field]=(float.fromhex(stats[field])+1).hex()
        elif field=='p':stats[field]='1900-01-01'
        elif field=='hit':stats[field]=[999999]
        else:stats[field]=1
        items['evening'].loc[i,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'))
    elif which=='witness':
        i=items['evening'].index[items['evening'].stats!=''][0];stats=json.loads(items['evening'].loc[i,'stats']);stats['sold']=str(Fraction(stats['sold'])+1)
        items['evening'].loc[i,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'))
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='selected':items['decisions'].loc[0,'selected']=not bool(items['decisions'].loc[0,'selected'])
    elif which=='order_status':items['orders'].loc[0,'status']='pending'
    elif which=='fee':items['ledger'].loc[0,'fee']+=.00001
    elif which=='ledger_clock':items['ledger'].loc[0,'timestamp']+=pd.Timedelta(minutes=1)
    elif which=='source_level':items['source_native'].loc[items['source_native'].R3.first_valid_index(),'R3']+=.01
    else:items['positions'].loc[0,'position']=.5
    with pytest.raises((ValueError,AssertionError,KeyError)):
        checked=verify_source(items,meta,'S5');verify_policy(items,meta,checked,'C125:S5-1','primary')


def test_saved_only_no_controller_or_assembler(both_archive,monkeypatch):
    from c125_saved import verify_artifacts
    import c125_independent_source,c125_events,c116_orders,c116_independent_execution,c118_sides,c118_independent_source,c104_book,c107_independent_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed financial strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'execution'),(OWN,'execute'),(AUTHOR,'evaluate'),(OWN,'generate'),(OWN,'crossings'),(OWN,'evening'),(AUTHOR,'assemble'),(OWN,'assemble'),(c125_events,'evaluate'),(c125_independent_source,'generate'),(c116_orders,'execution'),(c116_independent_execution,'execute'),(c118_sides,'evaluate'),(c118_independent_source,'crossings'),(c118_independent_source,'evening'),(c104_book,'assemble'),(c107_independent_book,'assemble')):monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==22




@pytest.mark.parametrize('gap',(4,5))
def test_previous_observed_date_four_calendar_day_boundary(gap):
    ctx=fake(1);dates={DAY:pd.Timestamp('2015-01-08'),P:pd.Timestamp('2015-01-09'),D:pd.Timestamp('2015-01-09')+pd.Timedelta(days=gap)}
    for c in ctx.values():
        for key in ('bars','standard'):
            b=c[key];b['vremya']=[dates[x.normalize()]+(x-x.normalize()) for x in b.vremya];b['den']=b.vremya.dt.normalize();b['decision_time']=b.vremya+pd.Timedelta(minutes=10)
        c['days'].index=pd.DatetimeIndex([dates[x] for x in c['days'].index])
    assert pair(ctx,1,day=dates[D]).reason==('accepted' if gap==4 else 'previous')


def test_observed_v0_date_not_skipped_to_an_older_previous():
    ctx=fake(1)
    for c in ctx.values():c['standard'].loc[c['standard'].den==P,'volume']=0.
    assert pair(ctx,1).reason=='slots'


def test_late_previous_bar_affects_floor_but_not_Cp():
    ctx=fake(1);data=prepare(ctx)['AFLT'];before=data['lower'][D]
    frame=ctx['AFLT']['standard'];frame.loc[subset(ctx['AFLT'],P,1080),['open','high','low','close']]=[300.,301.,299.,300.]
    after=prepare(ctx)['AFLT'];assert after['lower'][D]!=before
    assert after['cols']['close'][after['slots'][P][-1]]==90.
    # Direct slots never include this late row, history used to build the next day's floor does.
    assert after['slots'][P][-1]!=frame.index[subset(ctx['AFLT'],P,1080)][0]


@pytest.mark.parametrize('kind',(1,2,3))
def test_no_next_date_required_and_prefix_source_future_edit(kind):
    ctx=fake(kind);before=pair(ctx,kind)
    for c in ctx.values():
        last=c['standard'].iloc[-1].copy();last['vremya']=D+pd.Timedelta(days=1,minutes=600);last['den']=D+pd.Timedelta(days=1);last['bar']=len(c['bars']);last['decision_time']=last['vremya']+pd.Timedelta(minutes=10)
        last[['open','high','low','close']]=[200.,201.,199.,200.]
        for key in ('bars','standard'):c[key]=pd.concat([c[key],pd.DataFrame([last])],ignore_index=True)
        c['days'].loc[D+pd.Timedelta(days=1)]=[10.,100.]
    assert pair(ctx,kind).stats==before.stats


@pytest.mark.parametrize('kind',(1,3))
def test_exact_fractional_large_volume_and_volume_equality(kind):
    ctx=fake(kind)
    for c in ctx.values():
        c['standard']['volume']*=2.**900
    row=pair(ctx,kind);x=json.loads(row.stats)
    if kind==1:assert Fraction(x['base']).numerator.bit_length()>900
    else:assert Fraction(x['now'])>Fraction(x['prev']) and Fraction(x['now']).numerator.bit_length()>900
    ctx=fake(1);b=ctx['AFLT']['standard'];b.loc[subset(ctx['AFLT'],D,600),'low']=90.
    assert pair(ctx,1).reason=='touch'


@pytest.mark.parametrize('h,n,offset,accepted',((8,12,0,True),(7,12,0,False),(8,12,1,False),(9,12,1,True),(6,10,-1,True)))
def test_integer_breadth_threshold_equality(h,n,offset,accepted):
    ctx=fake(3)
    for j,t in enumerate(TICKERS[1:]):
        b=ctx[t]['standard']
        if j>=n:b.loc[subset(ctx[t],P,1060),'volume']=0.
        elif j>=h:b.loc[subset(ctx[t],D,600),'open']=100.
    row=pair(ctx,3,offset);assert row.admitted==accepted
    if not accepted:assert row.reason=='breadth'


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('field,minute',(('open',1100),('high',1100),('close',1060)))
def test_late_damage_boundary_history(market,role,field,minute):
    value=changed(market);d=next(d for d,(phase,k) in sorted(plan().items()) if d.year==2015 and phase=='d' and k==1)
    b=value['bary']['AFLT'];at=d+pd.Timedelta(minutes=minute);b.loc[b.vremya==at,field]=float('nan')
    with pytest.raises(ValueError) as err:role.central_result(value,'C125:S5-1')
    partial=err.value.c125_partial;assert {'evening','events','decisions','orders','ledger'}.issubset(partial)
    limit=at if field=='open' else at+pd.Timedelta(minutes=10)
    assert partial['ledger'].timestamp.lt(limit).all()
    if field=='high':assert ((partial['ledger'].ticker=='AFLT')&(partial['ledger'].timestamp==at)&(partial['ledger'].reason=='entry')).any()
    if field=='open':assert not ((partial['ledger'].ticker=='AFLT')&(partial['ledger'].timestamp==at)).any()


@pytest.mark.parametrize('role',ROLES)
def test_cache_rejects_changed_inputs_and_empty_calendar(role,market):
    cache=role.SourceCache();role.central_result(market,'C125:S5-1',cache=cache)
    value=changed(market);value['bary']['AFLT'].loc[0,'volume']+=1.
    with pytest.raises(ValueError):role.central_result(value,'C125:S5-1',cache=cache)
    for bad in (None,pd.DatetimeIndex([])):
        value=dict(market)
        if bad is None:value.pop('dni')
        else:value['dni']=bad
        with pytest.raises(ValueError):role.central_result(value,'C125:S5-1')


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('offset',([0],True,.0,2))
def test_invalid_offset(role,market,offset):
    with pytest.raises(ValueError):role.central_result(market,'C125:S5-1',offset=offset)


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_reference_exact_to_frozen118(market,strategy):
    import c118_independent_pipeline as REF
    before=tables(OWN,market,'C125:REF118-'+strategy);after=REF.central_result(market,'C118:'+strategy+'-1')['views']['primary']['tables']
    for key in ('crossings','evening','events','positions','dni','trades','rate','best5_selected','best5_ranking','best5_reduced_days'):
        pd.testing.assert_frame_equal(before[key],after[key],check_dtype=False)


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c125_stage import guarded
    from c125_store import RunStore
    from c125_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);d=next(d for d,(phase,k) in sorted(plan().items()) if d.year==2015 and phase=='d' and k==1)
    b=value['bary']['AFLT'];b.loc[b.vremya==d+pd.Timedelta(minutes=1110),'high']=np.nan
    name='C125:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text());assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'evening','events','decisions','orders','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_actual_late_p_changes_next_level_not_frozen_Cp(market,strategy):
    p=next(d for d,(phase,k) in sorted(plan().items()) if d.year==2015 and phase=='p' and k==1);d=next(x for x,(phase,k) in sorted(plan().items()) if x.year==2015 and phase=='d' and k==1)
    value=changed(market);b=value['bary']['AFLT'];b.loc[b.vremya==p+pd.Timedelta(minutes=1130),['open','high','low','close']]=[300.,301.,299.,300.]
    a=OWN.SourceCache();before=a.source(market,f'C125:{strategy}-1',0)
    c=OWN.SourceCache();after=c.source(value,f'C125:{strategy}-1',0)
    selected=lambda result:json.loads(next(r.stats for r in result['evening'].itertuples() if r.ticker=='AFLT' and r.day==d))
    assert selected(before)['F']!=selected(after)['F']
    for cache in (a,c):
        x=cache.prepared['AFLT'];assert x['cols']['close'][x['slots'][p][-1]]==10.
        assert selected(before)['W']==selected(after)['W']


def test_new_direct_date_loop_uses_arrays_not_dataframe_loc(monkeypatch):
    from pandas.core.indexing import _LocIndexer
    ctx=fake(3)
    def forbidden(*args,**kwargs):raise AssertionError('row-dependent dataframe loop')
    monkeypatch.setattr(pd.DataFrame,'iterrows',forbidden);monkeypatch.setattr(_LocIndexer,'__getitem__',forbidden)
    prepared=prepare(ctx);out=generate(ctx,prepared,'C125:S5-3','S5',3,False,0,None)
    assert sum(r.admitted for r in out['evening'].itertuples())==17


def test_generated_ablation_decisions_are_material(both_archive):
    outputs,_,cash=both_archive
    for s in ('S5','S6'):
        for number,control in ((1,'RECLAIM'),(2,'GAPUP'),(3,'OPENFLOW')):
            a,_=loaded(outputs['independent'],f'C125:{s}-{number}');b,_=loaded(outputs['independent'],f'C125:{control}-{s}')
            if cash:assert a['events'].empty and b['events'].empty
            else:assert len(b['events'])>len(a['events'])>0
            assert 'crossings' not in a and 'crossings' not in b
