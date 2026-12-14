"""Independent exact ratios, real delayed books and saved-only C116 proof."""
from pathlib import Path
from fractions import Fraction
import sys,json,copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c116_independent_pipeline as OWN
import c116_pipeline as AUTHOR
import c116_independent_source as M
from c116_independent_execution import simulate
from c116_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()};return value


def tables(role,market,name='C116:S5-1',**options):
    return role.central_result(market,name,**options)['views']['primary']['tables']


def day():return pd.bdate_range('2015-01-05',periods=9)[1]


@pytest.mark.parametrize('volumes',((.1,.2,.3,.4,.5),(2.**-1000,1.,2.,3.,2.**900),(1.,1.,1.,1.,1.)))
@pytest.mark.parametrize('k',(3,4,5))
def test_exact_ratio_and_crossproduct_parity(volumes,k):
    from c116_votes import packs
    stamps=pd.date_range('2022-01-03T10:00',periods=k+1,freq='10min')
    v=list(volumes)+[.7];raw=pd.DataFrame(dict(vremya=stamps,volume=v[:k+1]))
    own=M.ratios({'AFLT':{'standard':raw}},k)['AFLT'][stamps[-1]]
    a,b=packs(raw,pd.DatetimeIndex([stamps[-1]]),k)[stamps[-1]]
    assert own==Fraction(a,b)==k*Fraction.from_float(v[k])/sum(map(Fraction.from_float,v[:k]))


@pytest.mark.parametrize('n,a,b,own,expected',((8,6,4,1,(True,False,False)),(8,5,5,1,(False,False,True)),
    (8,6,5,2,(True,True,False)),(7,6,4,Fraction(1,2),(True,False,True))))
def test_strict_boundaries_predicates(n,a,b,own,expected):
    assert tuple(M.predicate(i,own,n,a,b) for i in (1,2,3))==expected


def test_masks_exclude_self_equal_and_incomplete():
    at=pd.Timestamp('2022-01-03T11:00');prepared={t:{at:Fraction(2)} for t in M.TICKERS}
    prepared['AFLT'][at]=Fraction(2);prepared['ALRS'][at]=Fraction(1);prepared['HYDR']={}
    own,peers,slower,faster=M.masks(prepared,'AFLT',at)
    assert own==2 and peers&1==0 and peers&4==0 and slower==2 and bin(faster).count('1')==14
    prepared['AFLT']={};own,p,s,f=M.masks(prepared,'AFLT',at)
    assert own is None and s==0 and f==faster and p==peers


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_all_six_native_sources_delayed_own_books(market,strategy,mechanism):
    name=f'C116:{strategy}-{mechanism}';a=tables(AUTHOR,market,name);b=tables(OWN,market,name)
    assert len(b['events'])>0 and b['ledger'].x.eq(1).sum()>0 and b['ledger'].x.eq(0).sum()>0
    for key in ('votes','events','decisions','orders','ledger'):
        pd.testing.assert_frame_equal(a[key].reset_index(drop=True),b[key].reset_index(drop=True),check_dtype=False)
    assert b['decisions'].selected.dtype==bool
    assert b['ledger'].loc[b['ledger'].x==1,'timestamp'].dt.strftime('%H:%M').eq('18:20').all()
    assert b['positions'].loc[b['positions'].vremya.dt.year<2015,'position'].eq(0).all()


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('k',(3,4,5))
def test_k_neighbours(market,role,k):
    b=tables(role,market,k=k)
    assert b['events'].source_id.str.endswith('|'+str(k)).all() and len(b['ledger'])>0


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('k',(True,4.,2,6,'4'))
def test_k_schema(market,role,k):
    with pytest.raises(ValueError):tables(role,market,k=k)


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('zero','missing','cold','seven','eight'))
def test_peer_eligibility_independent_of_indicators(market,role,kind):
    value=changed(market);at=day()+pd.Timedelta(minutes=640)
    if kind=='cold':
        value['bary']['ALRS']=value['bary']['ALRS'].loc[value['bary']['ALRS'].vremya.dt.normalize()>=day()]
    else:
        names=['ALRS'] if kind in ('zero','missing') else list(M.TICKERS)[1:10 if kind=='seven' else 9]
        for t in names:
            b=value['bary'][t]
            if kind=='missing':value['bary'][t]=b.loc[b.vremya!=at]
            else:b.loc[b.vremya==at,'volume']=0.
    b=tables(role,value);r=b['votes'].loc[(b['votes'].ticker=='AFLT') & (b['votes'].bar==value['bary']['AFLT'].index[value['bary']['AFLT'].vremya==day()+pd.Timedelta(minutes=660)][0])].iloc[0]
    if kind=='cold':assert r.peers&2 and r.n==16
    elif kind=='seven':assert r.n==7 and not r.hit
    elif kind=='eight':assert r.n==8
    else:assert not r.peers&2 and r.n==15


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
    for k in ('votes','events','decisions','orders'):
        clean=lambda f:f.loc[f.bar<cutoff].sort_values(['ticker','bar']).reset_index(drop=True)
        pd.testing.assert_frame_equal(clean(a[k]),clean(b[k]),check_dtype=False)


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c116_generated import markets,synthetic_provenance
    from c116_reproduce import operations
    from c116_stage import run_stage
    from c116_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c116_both_'+str(cash))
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
    print('C116_BOTH_CASH_PASS' if cash else 'C116_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C116:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','votes','orders','events','decisions','ledger'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c116_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('peers','slower','faster','n','first','complete','event_clock','decision_time','order_status','open_bar','fee'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c116_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent']
    view=json.loads(primary(root).read_text())['views']['primary']
    items={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    if cash:
        assert items['events'].empty
        return
    raw={t:f.reset_index(drop=True) for t,f in items['positions'].groupby('ticker',sort=False)}
    if which in ('peers','slower','faster','n'):items['votes'].loc[0,which]+=1
    elif which in ('first','complete'):items['votes'].loc[0,which]=not bool(items['votes'].loc[0,which])
    elif which=='event_clock':items['events'].loc[0,'signal_time']+=pd.Timedelta(minutes=1)
    elif which=='decision_time':items['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    elif which=='order_status':items['orders'].loc[0,'status']='div'
    elif which=='open_bar':items['orders'].loc[0,'open_bar']+=1
    else:items['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(items,view['metadata'],raw,'C116:S5-1')


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c116_saved import verify_artifacts
    import c116_votes,c116_orders,c116_independent_source,c116_independent_execution
    import c107_independent_book,c104_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'vote'),(AUTHOR,'execution'),
        (c116_votes,'vote'),(c116_votes,'packs'),(c116_orders,'execution'),(OWN,'execute'),(OWN,'generate'),
        (OWN,'assemble'),(AUTHOR,'assemble'),(c116_independent_source,'generate'),(c116_independent_source,'ratios'),
        (c116_independent_execution,'simulate'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c116_stage import guarded
    from c116_store import RunStore
    from c116_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=day()+pd.Timedelta(minutes=1100)
    b.loc[b.vremya==start,'high']=np.nan
    name='C116:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'votes','orders','events','decisions','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()


def event(stamp,bar=0,sid='source'):
    stamp=pd.Timestamp(stamp)
    return dict(ticker='AFLT',source_id=sid,strategy='S5',bar=bar,signal_time=stamp,
        signal_date=stamp.normalize(),signal_start=stamp-pd.Timedelta(minutes=10),admission_ready=True,Q0=1.,L_star=1.,reason='ready')


def mini(stamps,ban=False):
    times=pd.to_datetime(stamps)
    return pd.DataFrame(dict(vremya=times,open=10.,high=11.,low=9.,close=10.,volume=0.,zapret_div=ban,div=0.))


def test_own_delayed_holiday_cap_and_no_same_close_reentry():
    raw=mini(['2022-01-07T11:00','2022-01-07T18:27','2022-01-11T10:30','2022-01-11T18:20'])
    events=pd.DataFrame([event('2022-01-07T11:10'),event('2022-01-11T10:30',1,'next')])
    x,d,l,o=simulate(raw,events,'AFLT',pd.Timestamp('2022-01-11T19:00'))
    assert list(x)==[0.,1.,0.,0.] and list(l.reason)==['entry','cap']
    assert list(d.selected)==[True,False] and len(o)==1 and o.open_bar.iat[0]==1
    assert l.cap.iat[0]==pd.Timestamp('2022-01-10T10:30')


@pytest.mark.parametrize('stamp,status',(('2022-01-03T18:20','filled'),('2022-01-03T18:59','filled'),('2022-01-03T19:00','expired')))
def test_own_exact_entrywindow(stamp,status):
    raw=mini(['2022-01-03T11:00',stamp]);events=pd.DataFrame([event('2022-01-03T11:10')])
    x,d,l,o=simulate(raw,events,'AFLT',pd.Timestamp(stamp)+pd.Timedelta(minutes=10))
    assert o.status.iat[0]==status and len(l)==int(status=='filled')


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('which',('calendar','years','basket','negative','geometry'))
def test_strict_input_boundaries(market,role,which):
    value=changed(market);options={}
    if which=='calendar':value['dni']=value['dni'][:-1]
    elif which=='years':options['years']=[True]+list(range(2016,2022))
    elif which=='basket':del value['bary']['AFLT']
    elif which=='negative':value['bary']['AFLT'].loc[0,'volume']=-1.
    else:value['bary']['AFLT'].loc[0,'high']=1.
    with pytest.raises(ValueError):tables(role,value,**options)


@pytest.mark.parametrize('role',ROLES)
def test_rejected_cross_does_not_burn_quota_and_later_pass_does(market,role):
    value=changed(market);d=day()
    for t,b in value['bary'].items():
        at=d+pd.Timedelta(minutes=680);row=b.loc[b.vremya==d+pd.Timedelta(minutes=670)].iloc[0].copy()
        row['vremya']=at;row['volume']=1000. if t=='AFLT' else 100.
        if t=='AFLT':
            b.loc[b.vremya==d+pd.Timedelta(minutes=660),'volume']=100.
            b.loc[b.vremya==d+pd.Timedelta(minutes=670),['open','high','low','close']]=[100.,101.,99.,100.]
        value['bary'][t]=pd.concat([b,pd.DataFrame([row])],ignore_index=True).sort_values('vremya').reset_index(drop=True)
    out=tables(role,value);b=value['bary']['AFLT'];bars=list(b.index[(b.vremya.dt.normalize()==d)&b.vremya.dt.minute.isin((0,20))&(b.vremya.dt.hour==11)])
    rows=out['votes'].loc[(out['votes'].ticker=='AFLT')&out['votes'].bar.isin(bars)]
    assert len(rows)==2 and list(rows.hit)==[False,True] and list(rows['first'])==[False,True]
    e=out['events'].loc[(out['events'].ticker=='AFLT')&(out['events'].signal_date==d)].iloc[0]
    assert e.signal_start==d+pd.Timedelta(minutes=680)
