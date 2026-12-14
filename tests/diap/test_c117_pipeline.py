"""C117 generated exact-weight admissions and independent whole-book proof."""
from pathlib import Path
from fractions import Fraction
import sys
import json
import copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c117_independent_pipeline as OWN
import c117_pipeline as AUTHOR
import c117_independent_math as MATH
import c117_evening as AMATH
from c117_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


def points(prices,volumes):
    return pd.DataFrame(dict(bar=np.arange(len(prices)),open=prices,high=prices,low=prices,close=prices,volume=volumes))


def exact_parity(raw,mechanism,q=(0,1)):
    stats=MATH.statistics(raw,list(range(len(raw))),mechanism)
    text,reason,accepted=AMATH.statistics(list(raw.itertuples()),q,mechanism)
    assert MATH.canonical(stats)==text
    assert MATH.admitted(stats,q)==accepted
    assert reason==('empty' if stats['M']=='0' else 'accepted' if accepted else 'rejected')
    return stats,accepted


@pytest.mark.parametrize('mechanism',(1,2,3))
@pytest.mark.parametrize('volumes',((.1,.2,.3,.4),(1.,2.,3.,4.),(2.**-1000,1.,2.**900,.5),(2.**-1000,)*4))
def test_exact_binaryweights_and_huge_integers(volumes,mechanism):
    raw=points([10.,30.,20.,40.],volumes);stats,_=exact_parity(raw,mechanism)
    assert set(stats)=={'M','S','bars','prices','weights'}
    assert stats['weights']==[v.hex() for v in volumes]
    assert stats['prices']==[p.hex() for p in (10.,30.,20.,40.)]
    if volumes[0]==2.**-1000:
        assert max(max(abs(Fraction(stats[k]).numerator).bit_length(),Fraction(stats[k]).denominator.bit_length()) for k in ('M','S'))>64


@pytest.mark.parametrize('prices,mechanism,m,s',(([2.,1.,3.],2,1,1),([3.,1.,2.],2,1,-1),
    ([2.,1.,2.],2,1,0),([1.,3.,2.],3,1,1),([2.,3.,1.],3,1,-1),([2.,3.,2.],3,1,0),
    ([1.,2.,3.],2,0,0),([3.,2.,1.],3,0,0),([1.,1.,2.],2,0,0),([1.,1.,1.],1,3,0)))
def test_known_shapes_strict_middle_and_equal_endpoints(prices,mechanism,m,s):
    stats,_=exact_parity(points(prices,[1.]*len(prices)),mechanism)
    assert Fraction(stats['M'])==m and Fraction(stats['S'])==s


@pytest.mark.parametrize('mechanism',(1,2,3))
def test_within_half_permutation_changes_new_statistics(mechanism):
    a,_=exact_parity(points([1.,3.,2.,4.],[1.]*4),mechanism)
    b,_=exact_parity(points([3.,1.,2.,4.],[1.]*4),mechanism)
    assert (a['M'],a['S'])!=(b['M'],b['S'])


@pytest.mark.parametrize('q',((0,1),(-1,10),(1,10)))
def test_empty_mass_and_strict_q(q):
    assert not MATH.admitted(dict(M='0',S='0'),q)
    x=Fraction(*q);assert not MATH.admitted(dict(M='10',S=str(10*x)),q)
    assert MATH.admitted(dict(M='10',S=str(10*x+Fraction(1,2))),q)


def test_nonlocal_middle_all_overlapping_triples():
    raw=points([2.,1.,1.,3.],[1.]*4);stats,_=exact_parity(raw,2)
    assert stats['M']==stats['S']=='2'
    # Both low bars act as middle, equality never creates an extra triple.
    raw=points([2.,1.,3.,1.,4.],[1.]*5);stats,_=exact_parity(raw,2)
    assert stats['M']=='4' and stats['S']=='4'


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()}
    return value


def tables(role,market,name='C117:S5-1',**options):
    return role.central_result(market,name,**options)['views']['primary']['tables']


def date():return pd.bdate_range('2015-01-05',periods=3)[1]


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_genuine_all_six_native_evening_book_parity(market,strategy,mechanism):
    name=f'C117:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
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
        b.loc[mask & (b.vremya.dt.hour<17),['open','high','low','close']]=[100.,101.,99.,100.]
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
@pytest.mark.parametrize('minute,field,val',((670,'high',np.nan),(1070,'low',-1.),(1070,'open',-1.)))
def test_late_error_preserves_known_evening_and_prior_fills(market,role,minute,field,val):
    value=changed(market);b=value['bary']['AFLT'];stamp=date()+pd.Timedelta(minutes=minute)
    b.loc[b.vremya==stamp,field]=val
    with pytest.raises(ValueError) as error:role.central_result(value,'C117:S5-1')
    partial=error.value.c117_partial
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
@pytest.mark.parametrize('q',((0,1),(-1,10),(1,10)))
def test_finite_q_neighbours_no_other_changes(market,role,q):
    result=tables(role,market,q=q)
    assert result['events'].source_id.str.endswith('|'+str(q[0])+'/'+str(q[1])).all()
    assert result['ledger'].x.eq(1).sum()>0


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('q',([0,1],(True,1),(0.,1),(0,2),(1,2),(0,)))
def test_invalid_q_type_or_off_registry(market,role,q):
    with pytest.raises(ValueError):role.central_result(market,'C117:S5-1',q=q)


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c117_generated import markets,synthetic_provenance
    from c117_reproduce import operations
    from c117_stage import run_stage
    from c117_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c117_both_'+str(cash))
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
    print('C117_BOTH_CASH_PASS' if cash else 'C117_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C117:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','sources','evening','events','decisions','ledger','cancellations'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c117_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('M','S','weights','prices','bars','source_level','admitted','event_clock','decision_time','fee'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c117_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent']
    view=json.loads(primary(root).read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:
        assert items['sources'].empty
        return
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    row=items['evening'].index[items['evening'].stats!=''][0]
    if which in ('M','S','weights','prices','bars'):
        stats=json.loads(items['evening'].loc[row,'stats'])
        if which in ('M','S'):stats[which]=str(Fraction(stats[which])+1)
        elif which=='prices':stats['prices'][0]=(float.fromhex(stats['prices'][0])+1.).hex()
        elif which=='weights':stats['weights'][0]=(float.fromhex(stats['weights'][0])+1.).hex()
        else:stats['bars']=stats['bars'][1:]
        items['evening'].loc[row,'stats']=json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif which=='source_level':items['sources'].loc[0,'L_star']+=1.
    elif which=='admitted':items['evening'].loc[row,'admitted']=not bool(items['evening'].loc[row,'admitted'])
    elif which=='event_clock':items['events'].loc[0,'signal_time']+=pd.Timedelta(minutes=1)
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    else:items['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(items,view['metadata'],raw,'C117:S5-1')


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c117_saved import verify_artifacts
    import c117_evening,c117_independent_source,c117_independent_math,c107_independent_book,c104_book
    import c114_pipeline,c114_independent_pipeline
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'screen'),
        (c117_evening,'screen'),(c117_evening,'generate'),(c117_evening,'statistics'),(c117_evening,'order_totals'),(c117_independent_source,'statistics'),(c117_independent_source,'source_tables'),
        (OWN,'evening'),(OWN,'source_tables'),(OWN,'assemble'),(AUTHOR,'assemble'),
        (c117_independent_source,'evening'),(c117_independent_math,'statistics'),
        (c114_pipeline,'simulate'),(c114_independent_pipeline,'simulate'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c117_stage import guarded
    from c117_store import RunStore
    from c117_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=date()+pd.Timedelta(minutes=1070)
    b.loc[b.vremya==start,'high']=np.nan
    name='C117:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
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


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_two_points_pairs_valid_triples_short(market,role,mechanism):
    value=changed(market);d=date();b=value['bary']['AFLT'];mask=b.vremya.dt.normalize()==d
    minute=b.vremya.dt.hour*60+b.vremya.dt.minute
    b.loc[mask & (minute>660) & (minute<1060),'volume']=0.
    out=tables(role,value,f'C117:S5-{mechanism}')
    source=out['sources'].loc[(out['sources'].ticker=='AFLT')&(out['sources'].signal_date==d)].iloc[0]
    r=out['evening'].loc[out['evening'].source_id==source.source_id].iloc[0]
    if mechanism==1:assert r.reason=='accepted' and len(json.loads(r.stats)['bars'])==2
    else:assert r.reason=='short' and r.stats=='' and not r.admitted


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('mechanism',(2,3))
def test_monotonic_empty_mass_even_negative_neighbour(market,role,mechanism):
    value=changed(market);d=date();b=value['bary']['AFLT']
    for i,minute in enumerate((660,670,680,690,1060)):
        c=130.+5*i;b.loc[b.vremya==d+pd.Timedelta(minutes=minute),['open','high','low','close']]=[c,c+1,c-1,c]
    out=tables(role,value,f'C117:S5-{mechanism}',q=(-1,10))
    source=out['sources'].loc[(out['sources'].ticker=='AFLT')&(out['sources'].signal_date==d)].iloc[0]
    r=out['evening'].loc[out['evening'].source_id==source.source_id].iloc[0]
    assert r.reason=='empty' and not r.admitted and json.loads(r.stats)['M']=='0'


def test_lossless_arbitrary_fraction_publication_and_endpoint_ties():
    raw=points([2.,1.,3.,1.,4.],[2.**-1000]*5);stats,_=exact_parity(raw,2)
    decoded=json.loads(MATH.canonical(stats))
    assert decoded==stats and Fraction(decoded['M']).denominator.bit_length()>2900
    assert float(Fraction(decoded['M']))==0. and decoded['M']!='0'
