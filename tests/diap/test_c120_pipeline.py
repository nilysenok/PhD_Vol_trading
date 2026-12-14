"""Independent exact ratios, real delayed books and saved-only C120 proof."""
from pathlib import Path
from fractions import Fraction
import sys,json,copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c120_independent_pipeline as OWN
import c120_pipeline as AUTHOR
import c120_independent_source as M
from c116_independent_execution import simulate
from c120_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return value


def tables(role,market,name='C120:S5-1',**options):
    return role.central_result(market,name,**options)['views']['primary']['tables']


def day():return pd.bdate_range('2015-01-05',periods=9)[1]


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_all_six_native_sources_delayed_own_books(market,strategy,mechanism):
    name=f'C120:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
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
    from c120_generated import markets,synthetic_provenance
    from c120_reproduce import operations
    from c120_stage import run_stage
    from c120_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c120_both_'+str(cash))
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
    print('C120_BOTH_CASH_PASS' if cash else 'C120_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C120:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','evening','orders','events','decisions','ledger'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c120_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('mechanism,which',((1,'bars'),(1,'H'),(2,'bar'),(2,'U'),(2,'D'),(2,'T'),(3,'bars'),(3,'volumes'),(1,'event_clock'),(1,'decision_time'),(1,'order_status'),(1,'open_bar'),(1,'fee')))
def test_resealed_leaf_corruptions(both_archive,mechanism,which):
    from c120_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent'];name=f'C120:S5-{mechanism}'
    lifecycle=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    path=root/next(r['manifest'] for r in lifecycle if r['status']=='SUCCESS' and r['name']==name)
    view=json.loads(path.read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:return
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    row=items['evening'].index[items['evening'].admitted][0]
    if which in ('bars','H','bar','U','D','T','volumes'):
        stats=json.loads(items['evening'].loc[row,'stats'])
        if which=='bars':stats['bars'][0]+=1
        elif which=='H':stats['H']=(float.fromhex(stats['H'])+1.).hex()
        elif which=='bar':stats['bar']+=1
        elif which in ('U','D','T'):stats[which]=str(Fraction(stats[which])+1)
        else:stats['volumes'][0]=str(Fraction(stats['volumes'][0])+1)
        items['evening'].loc[row,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif which=='event_clock':items['events'].loc[0,'signal_time']+=pd.Timedelta(minutes=1)
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='order_status':items['orders'].loc[0,'status']='div'
    elif which=='open_bar':items['orders'].loc[0,'open_bar']+=1
    else:items['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(items,view['metadata'],raw,name)


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c120_saved import verify_artifacts
    import c120_events,c116_orders,c120_independent_source,c120_independent_events,c116_independent_execution
    import c107_independent_book,c104_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(AUTHOR,'evaluate'),(AUTHOR,'execution'),(OWN,'central_result'),(OWN,'execute'),
        (c120_events,'evaluate'),(OWN,'generate'),(OWN,'assemble'),(AUTHOR,'assemble'),(c120_independent_source,'generate'),
        (c120_independent_source,'above'),(c120_independent_source,'after_negative'),(c120_independent_source,'rising'),
        (c120_independent_events,'above'),(c120_independent_events,'after_negative'),(c120_independent_events,'rising'),
        (c116_independent_execution,'simulate'),(c116_orders,'execution'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c120_stage import guarded
    from c120_store import RunStore
    from c120_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=day()+pd.Timedelta(minutes=1100)
    b.loc[b.vremya==start,'high']=np.nan
    name='C120:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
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





def points(spec):
    day=pd.Timestamp('2022-01-03');rows=[]
    for i,(minute,o,c,low,high,v) in enumerate(spec):
        rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),minute=minute,bar=i,open=float(o),close=float(c),
            low=float(low),high=float(high),volume=float(v)))
    return pd.DataFrame(rows)


def exact_parity(frame,mechanism,offset=0):
    import c120_events as author
    import c120_independent_events as own
    rows=list(frame.itertuples());last=rows[-1];slots={r.minute:r for r in rows}
    a=(own.above,own.after_negative,own.rising)[mechanism-1](rows,offset,last)
    b=author.highs(slots,rows,offset) if mechanism==1 else author.flow(rows,offset) if mechanism==2 else author.rising(rows,offset)
    assert a==b
    return a


def high_points():
    return points([(650,100,100,99,101,5),(660,100,100,99,103,4),(670,100,100,99,102,3),
        (680,100,100,99,200,2),(1040,104,104,103,105,1),(1050,104,104,103,105,1),(1060,105,105,104,106,1)])


def test_A_topk_nesting_touch_and_time_ties():
    raw=high_points();hits=[exact_parity(raw,1,o)[1] for o in (-1,0,1)]
    assert hits==[True,True,False]
    raw.loc[5,'close']=103.;assert not exact_parity(raw,1)[1]
    raw=high_points();raw.loc[1,'volume']=5.
    s,_,_=exact_parity(raw,1);assert s['bars'][:2]==[0,1]
    raw.loc[6,'volume']=1e10;s,_,_=exact_parity(raw,1);assert 6 not in s['bars']


@pytest.mark.parametrize('offset,hit',((-1,True),(0,False),(1,False)))
def test_B_strict_known_rational_boundary_and_touch(offset,hit):
    raw=points([(660,100.5,99.5,99,101,10),(670,103,103,102,104,5),
        (680,97,97,96,98,2),(1060,101.5,101.5,101,102,2)])
    s,passed,why=exact_parity(raw,2,offset)
    assert s==dict(bar=0,U='5',D='2',T='9') and passed==hit and why==''
    raw.loc[1,['open','close']]=[103.5,102.5]
    assert exact_parity(raw,2,offset)[0]==s  # subsequent body direction is irrelevant


@pytest.mark.parametrize('volumes',((.1,.2,.3),(2.**-1000,1.,2.**900)))
def test_B_binary_fraction_and_lossless_big_denominator(volumes):
    raw=points([(660,100.5,99.5,99,101,10),(670,103,103,102,104,volumes[0]),
        (680,97,97,96,98,volumes[1]),(1060,103,103,102,104,volumes[2])])
    s,_,_=exact_parity(raw,2);v=list(map(Fraction.from_float,volumes))
    assert Fraction(s['U'])==v[0]+v[2] and Fraction(s['D'])==v[1] and Fraction(s['T'])==sum(v)
    assert json.loads(json.dumps(s))==s
    if volumes[0]==2.**-1000:assert Fraction(s['U']).denominator.bit_length()>900


def rising_points():
    return points([(650,10,11,9,12,3),(780,20,21,19,22,5),
        (910,30,31,29,32,4),(1060,33,33,32,34,1)])


@pytest.mark.parametrize('offset,hit',((-1,True),(0,True),(1,False)))
def test_V_inclusive_volume_boundary_and_selected_lows(offset,hit):
    raw=rising_points();s,passed,why=exact_parity(raw,3,offset)
    assert s==dict(bars=[0,1,2],volumes=['3','5','4']) and passed==hit and why==''
    raw.loc[3,'close']=32.;assert not exact_parity(raw,3,offset)[1]
    raw=rising_points();raw.loc[1,'low']=9.;assert not exact_parity(raw,3,offset)[1]


@pytest.mark.parametrize('mechanism',(1,2,3))
def test_no_replacement_or_rescue_after_selected_failure(mechanism):
    if mechanism==1:
        raw=high_points();raw.loc[0,'high']=300.
    elif mechanism==2:
        raw=points([(650,200,100,99,201,100),(660,100.5,99.5,99,101,10),
            (1060,110,110,109,111,5)])
    else:
        raw=rising_points();raw.loc[0,['open','close','low','high']]=[26.,27.,25.,28.]
    _,passed,_=exact_parity(raw,mechanism);assert not passed


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('missing','zero','cold','incomplete','support'))
def test_reason_priority_and_support_stats(market,role,kind):
    value=changed(market);d=day();b=value['bary']['AFLT'];base=d+pd.Timedelta(minutes=650)
    if kind=='missing':value['bary']['AFLT']=b.loc[b.vremya!=base]
    elif kind=='zero':b.loc[b.vremya==base,'volume']=0.
    elif kind=='cold':value['bary']['AFLT']=b.loc[b.vremya.dt.year>=2015]
    elif kind=='incomplete':b.loc[b.vremya==d+pd.Timedelta(minutes=1040),'volume']=0.
    else:
        minutes=b.vremya.dt.hour*60+b.vremya.dt.minute
        b.loc[(b.vremya.dt.normalize()==d)&(minutes>=650)&(minutes<=950),'volume']=0.
        b.loc[b.vremya==base,'volume']=1.
    out=tables(role,value);r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    assert r.reason==kind and not r.admitted and (r.stats=='')==(kind!='support')
    if kind=='support':assert len(json.loads(r.stats)['bars'])==1


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('mechanism',(2,3))
def test_empty_selected_support_witness(market,role,mechanism):
    value=changed(market);d=day();b=value['bary']['AFLT'];mask=b.vremya.dt.normalize()==d
    b.loc[mask,'open']=b.loc[mask,'close']
    out=tables(role,value,f'C120:S5-{mechanism}');r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    assert r.reason=='support' and not r.admitted
    s=json.loads(r.stats)
    assert s==(dict(bar=-1,U='0',D='0',T='0') if mechanism==2 else dict(bars=[-1,-1,-1],volumes=['0','0','0']))


def test_exact_interval_edges_and_third_part_excludes_final_bar():
    raw=high_points();raw.loc[3,'volume']=10.;raw.loc[3,['vremya','minute']]=[pd.Timestamp('2022-01-03T15:50'),950]
    raw=raw.sort_values('vremya').reset_index(drop=True);raw['bar']=range(len(raw))
    assert not exact_parity(raw,1)[1]
    raw.loc[3,['vremya','minute']]=[pd.Timestamp('2022-01-03T16:00'),960]
    assert exact_parity(raw,1)[1]
    raw=rising_points()
    for i,minute in enumerate((770,900,1050)):
        raw.loc[i,['vremya','minute']]=[pd.Timestamp('2022-01-03')+pd.Timedelta(minutes=minute),minute]
    raw.loc[3,['open','volume']]=[32.,1e10]
    s,hit,_=exact_parity(raw,3);assert hit and s['bars']==[0,1,2]


def test_B_last_candidate_time_and_strict_anchor_exclusion():
    raw=points([(950,100.5,99.5,99,101,10),(1060,103,103,102,104,5)])
    s,hit,_=exact_parity(raw,2);assert hit and s['T']=='5' and s['U']=='5'
    raw.loc[0,['vremya','minute']]=[pd.Timestamp('2022-01-03T16:00'),960]
    s,hit,why=exact_parity(raw,2);assert not hit and why=='support' and s['bar']==-1


@pytest.mark.parametrize('role',ROLES)
def test_new_source_admits_without_native_volume_qualified_break(market,role):
    value=changed(market);d=day();b=value['bary']['AFLT'];b.loc[b.vremya.dt.normalize()==d,'volume']=100.
    out=tables(role,value);r=out['evening'].loc[(out['evening'].ticker=='AFLT')&(out['evening'].day==d)].iloc[0]
    assert r.admitted
    n=out['source_native'];n=n.loc[(n.ticker=='AFLT')&(n.den==d)]
    assert not (n.cross_S5 & n.source_ready & (n.volume>=2*n.Vbar20)).any()


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('minute,field,event_count,filled',((1060,'high',0,False),(1070,'open',1,False),(1100,'high',1,True)))
def test_exact_error_boundary_preserves_only_known_admission(market,role,minute,field,event_count,filled):
    value=changed(market);d=day();b=value['bary']['AFLT'];stamp=d+pd.Timedelta(minutes=minute)
    b.loc[b.vremya==stamp,field]=-1. if field=='open' else np.nan
    with pytest.raises(ValueError) as error:role.central_result(value,'C120:S5-1')
    p=error.value.c120_partial
    e=p['events'].loc[(p['events'].ticker=='AFLT')&(p['events'].signal_date==d)]
    assert len(e)==event_count
    if event_count:
        orders=p['orders'].loc[p['orders'].ticker=='AFLT']
        assert len(orders)==1 and orders.status.iloc[0]==('filled' if filled else 'pending')
        assert (orders.open_bar.iloc[0]>=0)==filled
    assert bool(len(p['ledger']))==filled
