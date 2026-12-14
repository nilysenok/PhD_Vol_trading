"""C115 generated exact-weight admissions and independent whole-book proof."""
from pathlib import Path
from fractions import Fraction
import sys
import json
import copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c115_independent_pipeline as OWN
import c115_pipeline as AUTHOR
import c115_independent_math as MATH
import c115_evening as AMATH
from c115_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


def points(prices,volumes):
    return pd.DataFrame(dict(bar=np.arange(len(prices)),open=prices,high=prices,low=prices,close=prices,volume=volumes))


def exact_parity(raw,close,level,q=(3,5)):
    stats=MATH.statistics(raw,list(range(len(raw))),level,close)
    text,flags=AMATH.statistics(list(raw.itertuples()),close,level,q)
    assert MATH.canonical(stats)==text
    assert tuple(MATH.admitted(stats,close,level,i,q) for i in (1,2,3))==tuple(flags)
    return stats,flags


@pytest.mark.parametrize('volumes',((.1,.2,.3),(1.,2.,3.),(2.**-1000,1.,2.**900),(1.,2.,1000000.)))
def test_exact_binaryweights_odd_split_and_bigbar(volumes):
    raw=points([10.,20.,30.],volumes)
    stats,_=exact_parity(raw,30.,25.)
    weights=[Fraction.from_float(v) for v in volumes]
    assert Fraction(stats['V'])==sum(weights) and Fraction(stats['F'])==weights[0]
    assert Fraction(stats['G'])==sum(weights[1:])
    assert Fraction(stats['P'])==weights[0]*sum(weights[1:])
    if volumes==(.1,.2,.3):assert Fraction(stats['V'])!=Fraction.from_float(sum(volumes))


def test_strict_volume_boundary_and_price_ties():
    raw=points([10.,20.],[3.,2.]);raw.loc[1,['high','low']]=[60.,10.]
    stats,flags=exact_parity(raw,20.,15.)
    assert Fraction(stats['D'])==Fraction(3) and not flags[0] and not flags[2]
    assert MATH.admitted(stats,20.,15.,1,(1,2))
    assert not MATH.admitted(stats,20.,15.,1,(7,10))
    equal=points([10.,10.],[1.,1.]);stats,flags=exact_parity(equal,10.,10.)
    assert stats['D']==stats['L']==stats['P']=='0' and not any(flags)


def test_same_means_distinct_pair_order_and_hypotheses():
    a=points([10.,12.,11.,11.],[1.]*4);b=points([10.,12.,10.,12.],[1.]*4)
    aa,_=exact_parity(a,11.,10.);bb,_=exact_parity(b,12.,10.)
    assert Fraction(aa['P'])==2 and Fraction(bb['P'])==1
    assert sum(a.close.iloc[:2])==sum(a.close.iloc[2:])==sum(b.close.iloc[:2])==sum(b.close.iloc[2:])
    _,flags=exact_parity(points([20.,20.,10.,10.],[1.]*4),21.,15.)
    assert flags==(True,False,False)
    _,flags=exact_parity(points([10.,20.],[2.,3.]),20.,15.)
    assert flags==(False,True,False)


def test_H3_implies_H1_before_position_state():
    for volumes in ((1.,1.,1.,1.),(.1,10.,100.,1.)):
        raw=points([5.,5.,20.,15.],volumes)
        stats,flags=exact_parity(raw,21.,10.)
        assert not flags[2] or flags[0]


@pytest.mark.parametrize('q',((3,5),(1,2),(7,10)))
def test_unequal_binary_weight_numerator_crossproducts(q):
    raw=points([10.,30.,20.,40.,35.],[.1,.2,.4,.8,1.6])
    stats,_=exact_parity(raw,35.,25.,q)
    assert set(stats)=={'V','F','G','D','L','P','bars','prices'}
    assert stats['prices']==[float(p).hex() for p in (10,30,20,40,35)]


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()}
    return value


def tables(role,market,name='C115:S5-1',**options):
    return role.central_result(market,name,**options)['views']['primary']['tables']


def date():return pd.bdate_range('2015-01-05',periods=3)[1]


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_genuine_all_six_native_evening_book_parity(market,strategy,mechanism):
    name=f'C115:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
    assert len(b['events'])>0 and b['ledger'].x.eq(1).sum()>0 and b['ledger'].x.eq(0).sum()>0
    for key in ('sources','evening','events','decisions','cancellations'):
        sort=['ticker','bar'] if key!='cancellations' else ['ticker','bar']
        pd.testing.assert_frame_equal(a[key].sort_values(sort).reset_index(drop=True),
            b[key].sort_values(sort).reset_index(drop=True),check_dtype=False)
    assert b['events'].signal_start.dt.strftime('%H:%M').eq('17:40').all()
    assert b['events'].signal_time.dt.strftime('%H:%M').eq('17:50').all()
    assert b['ledger'].loc[b['ledger'].x==1,'timestamp'].dt.strftime('%H:%M').eq('17:50').all()
    assert b['decisions'].selected.dtype==bool
    assert b['positions'].loc[b['positions'].vremya.dt.year<2015,'position'].eq(0).all()


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('missing','zero','short'))
def test_evening_unavailable_no_replacement(market,role,kind):
    value=changed(market);day=date();b=value['bary']['AFLT'];last=day+pd.Timedelta(minutes=1060)
    if kind=='missing':value['bary']['AFLT']=b.loc[b.vremya!=last]
    elif kind=='zero':b.loc[b.vremya==last,'volume']=0.
    else:
        # Move the first native source to the final slot; S5 can see it, but U has one point.
        mask=b.vremya.dt.normalize()==day
        b.loc[mask & (b.vremya.dt.hour<17),'volume']=0.
        b.loc[b.vremya==last,'volume']=3000.
    result=tables(role,value)
    candidates=result['evening'].loc[result['evening'].ticker=='AFLT']
    if kind!='short':assert candidates.reason.eq(kind).any()
    else:assert candidates.reason.eq('short').any()
    assert not result['events'].loc[(result['events'].ticker=='AFLT')&(result['events'].signal_date==day)].shape[0]


@pytest.mark.parametrize('role',ROLES)
def test_v0_actual_open_gap_div_and_no_fee(market,role):
    value=changed(market);at=date()+pd.Timedelta(minutes=1070);b=value['bary']['AFLT']
    b.loc[b.vremya==at,['open','high','low','close','volume']]=[50.,51.,49.,50.,0.]
    result=tables(role,value)
    row=result['ledger'].loc[(result['ledger'].ticker=='AFLT')&(result['ledger'].timestamp==at)].iloc[0]
    assert row.price==50. and row.fee==.0005
    b.loc[b.vremya==at,'zapret_div']=True
    result=tables(role,value)
    assert not result['ledger'].loc[(result['ledger'].ticker=='AFLT')&(result['ledger'].timestamp==at)].shape[0]
    assert result['cancellations'].loc[result['cancellations'].ticker=='AFLT'].shape[0]>=1


@pytest.mark.parametrize('role',ROLES)
def test_first_out_of_window_source_burns_later_ready(market,role):
    value=changed(market);day=date();b=value['bary']['AFLT']
    b.loc[b.vremya==day+pd.Timedelta(minutes=630),['open','high','low','close','volume']]=[130.,131.,129.,130.,3000.]
    result=tables(role,value)
    source=result['sources'].loc[(result['sources'].ticker=='AFLT')&(result['sources'].signal_date==day)]
    assert len(source)==1 and source.reason.iloc[0]=='window'
    row=result['evening'].loc[result['evening'].source_id==source.source_id.iloc[0]].iloc[0]
    assert row.reason=='window' and row.end_bar==-1 and row.stats=='' and not row.admitted


@pytest.mark.parametrize('role',ROLES)
def test_v0_removed_before_odd_split_and_frozen_source_level(market,role):
    value=changed(market);day=date();b=value['bary']['AFLT']
    b.loc[b.vremya==day+pd.Timedelta(minutes=680),'volume']=0.
    result=tables(role,value,'C115:S5-3')
    row=result['evening'].loc[(result['evening'].ticker=='AFLT')&result['evening'].admitted].iloc[0]
    stats=json.loads(row.stats)
    assert len(stats['bars'])==5
    assert Fraction(stats['F'])+Fraction(stats['G'])==Fraction(stats['V'])
    assert stats['prices']==[float(((b.high.iloc[i]+b.low.iloc[i])+b.close.iloc[i])/3).hex() for i in stats['bars']]


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('minute,field,val',((670,'high',np.nan),(1070,'low',-1.),(1070,'open',-1.)))
def test_late_error_preserves_known_evening_and_prior_fills(market,role,minute,field,val):
    value=changed(market);b=value['bary']['AFLT'];stamp=date()+pd.Timedelta(minutes=minute)
    b.loc[b.vremya==stamp,field]=val
    with pytest.raises(ValueError) as error:role.central_result(value,'C115:S5-1')
    partial=error.value.c115_partial
    assert {'sources','evening','events'}.issubset(partial)
    if minute==670:assert partial['evening'].empty
    elif field=='open':assert len(partial['events'])>0 and partial['ledger'].empty
    else:assert len(partial['events'])>0 and len(partial['ledger'])>0


@pytest.mark.parametrize('role',ROLES)
def test_source_and_evening_future_valid_edit_preserves_past(market,role):
    value=changed(market)
    for b in value['bary'].values():b.loc[b.vremya.dt.year>=2021,['open','high','low','close']]*=2
    before=tables(role,market);after=tables(role,value)
    for key in ('sources','evening','events','decisions'):
        early=lambda f:f.loc[f.bar<300].sort_values(['ticker','bar']).reset_index(drop=True)
        pd.testing.assert_frame_equal(early(before[key]),early(after[key]),check_dtype=False)


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('q',((3,5),(1,2),(7,10)))
def test_finite_q_neighbours_no_other_changes(market,role,q):
    result=tables(role,market,q=q)
    assert result['events'].source_id.str.endswith('|'+str(q[0])+'/'+str(q[1])).all()
    assert result['ledger'].x.eq(1).sum()>0


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('q',([3,5],(True,5),(3.,5),(6,10),(0,1),(3,)))
def test_invalid_q_type_or_off_registry(market,role,q):
    with pytest.raises(ValueError):role.central_result(market,'C115:S5-1',q=q)


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c115_generated import markets,synthetic_provenance
    from c115_reproduce import operations
    from c115_stage import run_stage
    from c115_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c115_both_'+str(cash))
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
    print('C115_BOTH_CASH_PASS' if cash else 'C115_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C115:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','sources','evening','events','decisions','ledger','cancellations'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c115_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('V','P','L','prices','bars','source_level','admitted','event_clock','decision_time','fee'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c115_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent']
    view=json.loads(primary(root).read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:
        assert items['sources'].empty
        return
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    row=items['evening'].index[items['evening'].stats!=''][0]
    if which in ('V','P','L','prices','bars'):
        stats=json.loads(items['evening'].loc[row,'stats'])
        if which in ('V','P','L'):stats[which]=str(Fraction(stats[which])+1)
        elif which=='prices':stats['prices'][0]=float.fromhex(stats['prices'][0]).__add__(1.).hex()
        else:stats['bars']=stats['bars'][1:]
        items['evening'].loc[row,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif which=='source_level':items['sources'].loc[0,'L_star']+=1.
    elif which=='admitted':items['evening'].loc[row,'admitted']=not bool(items['evening'].loc[row,'admitted'])
    elif which=='event_clock':items['events'].loc[0,'signal_time']+=pd.Timedelta(minutes=1)
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    else:items['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(items,view['metadata'],raw,'C115:S5-1')


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c115_saved import verify_artifacts
    import c115_evening,c115_independent_source,c115_independent_math,c107_independent_book,c104_book
    import c114_pipeline,c114_independent_pipeline
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'screen'),
        (c115_evening,'screen'),(c115_evening,'generate'),(c115_evening,'statistics'),(c115_independent_source,'source_tables'),
        (OWN,'evening'),(OWN,'source_tables'),(OWN,'assemble'),(AUTHOR,'assemble'),
        (c115_independent_source,'evening'),(c115_independent_math,'statistics'),
        (c114_pipeline,'simulate'),(c114_independent_pipeline,'simulate'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c115_stage import guarded
    from c115_store import RunStore
    from c115_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=date()+pd.Timedelta(minutes=1070)
    b.loc[b.vremya==start,'high']=np.nan
    name='C115:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'sources','evening','events','decisions','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()
