"""Independent exact ratios, real delayed books and saved-only C119 proof."""
from pathlib import Path
from fractions import Fraction
import sys,json,copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c119_independent_pipeline as OWN
import c119_pipeline as AUTHOR
import c119_independent_source as M
from c116_independent_execution import simulate
from c119_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return value


def tables(role,market,name='C119:S5-1',**options):
    return role.central_result(market,name,**options)['views']['primary']['tables']


def day():return pd.bdate_range('2015-01-05',periods=9)[1]


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_all_six_native_sources_delayed_own_books(market,strategy,mechanism):
    name=f'C119:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
    assert len(b['events'])>0 and b['ledger'].x.eq(1).sum()>0 and b['ledger'].x.eq(0).sum()>0
    for key in ('evening','events','decisions','orders','ledger'):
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
    for k in ('events','decisions','orders'):
        clean=lambda f:f.loc[f.bar<cutoff].sort_values(['ticker','bar']).reset_index(drop=True)
        pd.testing.assert_frame_equal(clean(a[k]),clean(b[k]),check_dtype=False)


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c119_generated import markets,synthetic_provenance
    from c119_reproduce import operations
    from c119_stage import run_stage
    from c119_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c119_both_'+str(cash))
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
    print('C119_BOTH_CASH_PASS' if cash else 'C119_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C119:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','evening','orders','events','decisions','ledger'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c119_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('mechanism,which',((1,'R'),(1,'first'),(2,'J'),(2,'a'),(2,'mid'),(3,'L'),(3,'volume'),(3,'tau'),(3,'low'),(3,'start'),(1,'event_clock'),(1,'decision_time'),(1,'order_status'),(1,'open_bar'),(1,'fee')))
def test_resealed_leaf_corruptions(both_archive,mechanism,which):
    from c119_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent'];name=f'C119:S5-{mechanism}'
    lifecycle=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    path=root/next(r['manifest'] for r in lifecycle if r['status']=='SUCCESS' and r['name']==name)
    view=json.loads(path.read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:return
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    row=items['evening'].index[items['evening'].admitted][0]
    if which in ('R','first','J','a','mid','L','volume','tau','low','start'):
        stats=json.loads(items['evening'].loc[row,'stats'])
        if which in ('first','a','mid'):stats[which]+=1
        elif which in ('R','J'):stats[which]=stats[which][1:]
        elif which=='L':stats['L']=(float.fromhex(stats['L'])+1.).hex()
        elif which=='volume':stats['pairs'][0][3]=str(Fraction(stats['pairs'][0][3])+1)
        elif which=='tau':stats['pairs'][0][4]+=1
        elif which=='low':stats['pairs'][0][2]=(float.fromhex(stats['pairs'][0][2])+1.).hex()
        else:stats['pairs'][0][0]+=1
        items['evening'].loc[row,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif which=='event_clock':items['events'].loc[0,'signal_time']+=pd.Timedelta(minutes=1)
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='order_status':items['orders'].loc[0,'status']='div'
    elif which=='open_bar':items['orders'].loc[0,'open_bar']+=1
    else:items['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(items,view['metadata'],raw,name)


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c119_saved import verify_artifacts
    import c119_events,c116_orders,c119_independent_source,c119_independent_events,c116_independent_execution
    import c107_independent_book,c104_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(AUTHOR,'evaluate'),(AUTHOR,'execution'),(OWN,'central_result'),(OWN,'execute'),
        (c119_events,'recovery'),(c119_events,'ranking'),(c119_events,'excursions'),(c119_events,'evaluate'),
        (OWN,'generate'),(OWN,'assemble'),(AUTHOR,'assemble'),(c119_independent_source,'generate'),
        (c119_independent_source,'recovery'),(c119_independent_source,'ranks'),(c119_independent_source,'excursions'),
        (c119_independent_events,'recovery'),(c119_independent_events,'ranks'),(c119_independent_events,'excursions'),
        (c116_independent_execution,'simulate'),(c116_orders,'execution'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c119_stage import guarded
    from c119_store import RunStore
    from c119_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=day()+pd.Timedelta(minutes=1100)
    b.loc[b.vremya==start,'high']=np.nan
    name='C119:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'evening','orders','events','decisions','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()




def tiny():
    times=pd.date_range('2022-01-03T10:50','2022-01-03T17:40',freq='10min')
    return pd.DataFrame(dict(vremya=times,bar=np.arange(len(times)),open=100.,high=101.,low=99.,close=100.,volume=1.))


def setslot(raw,minute,**values):
    stamp=pd.Timestamp('2022-01-03')+pd.Timedelta(minutes=minute)
    for key,value in values.items():raw.loc[raw.vremya==stamp,key]=value


def test_A_first_counts_terminal_loss_and_missing_skip():
    from c119_independent_events import recovery
    b=tiny();d=pd.Timestamp('2022-01-03')
    for minute in (720,730,740):setslot(b,minute,open=99.)
    s,hit=recovery(b,d,3);assert hit and len(s['R'])==3 and s['G']==[]
    assert s['first']==int(b.index[b.vremya==d+pd.Timedelta(minutes=740)][0])
    for minute in (750,760,770):setslot(b,minute,open=101.)
    s,hit=recovery(b,d,3);assert not hit and len(s['G'])==3 and s['first']>=0
    b=b.loc[b.vremya!=d+pd.Timedelta(minutes=730)]
    s,hit=recovery(b,d,3);assert not hit and len(s['R'])==1


def pairframe():
    b=tiny()
    for minute,close,volume in ((660,98.,1.),(670,100.,3.),(680,99.,1.),(690,100.,2.)):
        setslot(b,minute,close=close,volume=volume)
    return b


@pytest.mark.parametrize('offset,expected',((-1,False),(0,True),(1,True)))
def test_V_known_boundaries_first_two_and_exact_volume(offset,expected):
    from c119_independent_events import excursions
    b=pairframe();s,hit,broken=excursions(b,pd.Timestamp('2022-01-03'),100.,offset)
    assert hit==expected and not broken and len(s['pairs'])==2
    assert [r[3:] for r in s['pairs']]==[['4',1],['3',1]]
    # Damage after pair completion cannot undo that pair.
    b=b.loc[b.vremya!=pd.Timestamp('2022-01-03T12:00')]
    assert excursions(b,pd.Timestamp('2022-01-03'),100.,offset)==(s,hit,broken)


@pytest.mark.parametrize('kind',('gap','zero','depthtie','volumetie','duration','belowstart'))
def test_V_refusal_and_no_replacement(kind):
    from c119_independent_events import excursions
    b=pairframe();d=pd.Timestamp('2022-01-03')
    if kind=='gap':b=b.loc[b.vremya!=d+pd.Timedelta(minutes=660)]
    elif kind=='zero':setslot(b,660,volume=0.)
    elif kind=='depthtie':setslot(b,680,close=98.)
    elif kind=='volumetie':setslot(b,690,volume=3.)
    elif kind=='duration':
        setslot(b,690,close=99.,volume=.1);setslot(b,700,volume=.1)
    else:setslot(b,650,close=99.)
    s,hit,broken=excursions(b,d,100.,0)
    assert not hit and broken==(kind in ('gap','zero'))
    if kind=='belowstart':assert len(s['pairs'])==1


def test_V_lossless_subnormal_volume():
    from c119_independent_events import excursions
    b=pairframe();b.volume*=2.**-1000
    s,hit,broken=excursions(b,pd.Timestamp('2022-01-03'),100.,0)
    assert hit and not broken and Fraction(s['pairs'][0][3]).denominator.bit_length()>900
    assert json.loads(json.dumps(s))==s


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('missing','zero','cold','incomplete','support','broken'))
def test_priority_reason_and_witness_schema(market,role,kind):
    value=changed(market);d=day();b=value['bary']['AFLT'];base=d+pd.Timedelta(minutes=650)
    name='C119:S5-2' if kind in ('incomplete','support') else 'C119:S5-3'
    if kind=='missing':value['bary']['AFLT']=b.loc[b.vremya!=base]
    elif kind=='zero':b.loc[b.vremya==base,'volume']=0.
    elif kind=='cold':
        value['bary']['AFLT']=b.loc[b.vremya.dt.year>=2015]
    elif kind=='incomplete':b.loc[b.vremya==d+pd.Timedelta(minutes=770),'volume']=0.
    elif kind=='support':
        for t in list(value['bary'])[1:10]:value['bary'][t].loc[value['bary'][t].vremya==d+pd.Timedelta(minutes=770),'volume']=0.
    else:value['bary']['AFLT']=b.loc[b.vremya!=d+pd.Timedelta(minutes=660)]
    out=tables(role,value,name);r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    assert r.reason==kind and not r.admitted
    assert (r.stats=='')==(kind in ('missing','zero','cold','incomplete'))


@pytest.mark.parametrize('role',ROLES)
def test_B_exact_common_J_eight_and_own_exclusion(market,role):
    value=changed(market);d=day()
    for t in list(value['bary'])[1:9]:
        b=value['bary'][t];b.loc[b.vremya==d+pd.Timedelta(minutes=770),'volume']=0.
    out=tables(role,value,'C119:S5-2');r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    s=json.loads(r.stats);assert len(s['J'])==8 and 'AFLT' not in s['J'] and s['J']==sorted(s['J'])
    assert s['a']==0 and s['b']==8 and r.admitted


@pytest.mark.parametrize('role',ROLES)
def test_guard_after_mechanism_and_first_event_without_native_volume(market,role):
    value=changed(market);d=day();b=value['bary']['AFLT']
    b.loc[b.vremya==d+pd.Timedelta(minutes=1060),['open','high','low','close']]=[90.,91.,89.,90.]
    out=tables(role,value);r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    assert r.reason=='guard' and not r.admitted and json.loads(r.stats)['first']>=0


def rank_context(base,mid,last):
    b=tiny().iloc[[0,12,41]].copy();b.close=[base,mid,last]
    return dict(bars=b)


@pytest.mark.parametrize('b',(4,5,6))
@pytest.mark.parametrize('offset',(-1,0,1))
def test_B_strict_rational_boundaries(b,offset):
    from c119_independent_events import ranks
    from c114_independent_source import TICKERS
    ctx={t:dict(bars=tiny().iloc[:0]) for t in TICKERS};ctx['AFLT']=rank_context(1.,1.,1.)
    for i,t in enumerate(TICKERS[1:9]):ctx[t]=rank_context(1.,.5 if i<2 else 2.,.5 if i<b else 2.)
    stats,hit,n=ranks(ctx,'AFLT',pd.Timestamp('2022-01-03'),12,offset)
    assert n==8 and stats['a']==2 and stats['b']==b and hit==(8*b>(4+offset)*8)


def test_B_binary_division_alias_does_not_create_rank_tie():
    from c119_independent_events import ranks
    from c114_independent_source import TICKERS
    one=np.nextafter(1.,2.);two=np.nextafter(one,2.)
    assert one/two==1./one and Fraction(float(one))/Fraction(float(two))>Fraction(1)/Fraction(float(one))
    ctx={t:dict(bars=tiny().iloc[:0]) for t in TICKERS};ctx['AFLT']=rank_context(two,.5,one)
    for t in TICKERS[1:9]:ctx[t]=rank_context(one,1.,1.)
    stats,hit,n=ranks(ctx,'AFLT',pd.Timestamp('2022-01-03'),12,0)
    assert hit and n==8 and stats['a']==0 and stats['b']==8
