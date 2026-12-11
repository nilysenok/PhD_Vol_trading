"""C108 fake-only independent financial/model/causality checks."""
import copy
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE=Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0,str(BASE))
import c108_independent_fit as M
import c108_independent_teacher as T
import c108_independent_training as Y


@pytest.mark.parametrize('n,d,want',[(1,2,0),(3,2,2),(-1,2,0),(-3,2,-2),(5,2,2),(-5,2,-2),(10**50+1,2,5*10**49)])
def test_model_exact_rational_half_even(n,d,want):
    assert M.even(n,d)==want


@pytest.mark.parametrize('head',list(M.EDGES))
def test_model_bins_equality_lower_and_nonfinite(head):
    for f,edges in enumerate(M.EDGES[head]):
        for k,edge in enumerate(edges):
            row=[0.]*len(M.EDGES[head]);row[f]=edge
            assert M.bins([row],head)[0][f]==k
            row[f]=np.nextafter(edge,np.inf)
            assert M.bins([row],head)[0][f]==k+1
    with pytest.raises(ValueError):
        M.bins([[math.nan]*len(M.EDGES[head])],head)


@pytest.mark.parametrize('width',[8,10,12])
def test_model_scalar_histogram_32stage_exact(width):
    matrix=[];target=[]
    for a,b,y in [(0,0,-900),(0,7,100),(7,0,200),(7,7,1600)]:
        matrix.extend([[a,b,a]+[3]*(width-3)]*100);target.extend([y]*100)
    scalar=M.fit(matrix,target);fast=M.fit(matrix,target,histogram=True)
    assert scalar==fast and len(fast['trees'])==32
    assert fast['trees'][0]['feature']==0
    assert fast['trees'][0]['boundary']==0
    assert fast['trees'][0]['left']['feature']==1
    assert M.predict(fast,matrix)==M.predict(scalar,matrix)
    assert [r['path'] for r in fast['trace'] if r['stage']==0]==['','L','R','LL','LR','RL','RR']


def test_model_known_action_units_strict_ties_no_doublefee():
    assert not M.action('M1',9600000,a=1/64)
    assert M.action('M1',9600001,a=1/64)
    assert not M.action('N',160000,duration=1000000,rate=.0365)
    assert M.action('N',160001,duration=1000000,rate=.0365)
    assert M.action('N',150001,duration=-1000000,rate=.0365)
    assert not M.action('N',200000,duration=1000000,rate=math.nan)
    assert M.action('CONT',0) and not M.action('CONT',1)


def teacher_fixture():
    times=pd.to_datetime(['2014-12-29 10:00','2014-12-30 10:00',
        '2015-01-02 10:00','2015-01-02 11:50','2015-01-02 12:00',
        '2015-01-02 12:50','2015-01-02 13:00','2015-01-02 18:00',
        '2015-01-05 10:00','2015-01-05 11:50','2015-01-05 12:00'])
    raw=pd.DataFrame(dict(vremya=times,open=100.,high=110.,low=90.,close=100.,volume=1.,div=0.))
    raw.loc[8,'open']=110.;raw.loc[8,'close']=110.;raw.loc[8,'div']=.01
    calendar=pd.to_datetime(['2014-12-29','2014-12-30','2015-01-02','2015-01-03','2015-01-05'])
    rates=pd.Series(.365,index=calendar)
    return raw,calendar,rates


@pytest.mark.parametrize('entry,keep,exit',[(4,10,6),(4,10,8),(4,10,10),(2,8,7)])
def test_teacher_paired_shortcut_exact_whole_original_prefix(entry,keep,exit):
    from c107_independent_teacher import unit_excess
    raw,calendar,rates=teacher_fixture();source=T.prepare(raw,calendar,rates)
    value=T.campaign(source,entry,keep);pair=T.paired(source,value,exit)
    whole_keep=unit_excess(raw,calendar,rates,entry,keep)
    whole_exit=unit_excess(raw,calendar,rates,entry,exit)
    assert value['y_exc']==whole_keep['y_exc']
    assert pair['exit']['y_exc']==whole_exit['y_exc']
    assert pair['ticks']==round((whole_keep['y_exc']-whole_exit['y_exc'])/1e-8)
    assert pair['label_end']==pd.Timestamp('2015-01-06')
    if keep==exit:
        assert pair['ticks']==0


def test_teacher_entryday_fraction_carry_max_div_and_calendar():
    raw,calendar,rates=teacher_fixture();source=T.prepare(raw,calendar,rates)
    keep=T.campaign(source,4,10);pair=T.paired(source,keep,8)
    first=keep['days'][0];last=pair['exit']['days'][-1]
    assert first['calendar_gap']==3 and first['eksp']==4/6
    assert last['eksp']==1 and last['calendar_gap']==2
    assert last['dividend']==.87*.01 and last['fee']==.0005
    assert math.isclose(sum(r['fee'] for r in keep['days']),.001)
    assert pair['exit']['days'][-1]['rf_cost']==keep['days'][-1]['rf_cost']
    assert first['rf_cost']!=((3/24)*.001)


def test_teacher_nextopen_cap_same_valid_zero_node():
    raw,calendar,rates=teacher_fixture();source=T.prepare(raw,calendar,rates)
    deadline=pd.Timestamp('2015-01-03 18:00')
    nodes=T.node_indices(source,4,8,deadline,80.,120.)
    assert 5 in nodes
    pair=T.paired(source,T.campaign(source,4,8),8)
    assert pair['ticks']==0


def test_causal_generic2022_strict_closed_purge_not_node_time():
    rows=[]
    for i,end in enumerate(['2021-12-31','2022-01-01','2022-01-02']):
        rows.append(dict(sample_id=str(i),ticker='T',centre_id='S5-3',paper_id='parent',
            signal_time=pd.Timestamp('2021-12-20'),node_time=pd.Timestamp('2021-12-21'),
            label_end=pd.Timestamp(end),defined=True,status='closed',features=[0.]*12,targets={'CONT':1}))
    assert [r['sample_id'] for r in Y.select(rows,2022,'CONT')]==['0']
    pop=dict(context={'calendar':pd.to_datetime(['2021-12-20','2022-01-03'])},nodes=rows,papers=[])
    models=Y.annual(pop,'S5-3')
    assert set(models)=={2021,2022} and not models[2022]['CONT']['valid']
    assert models[2022]['CONT']['selected_ids']==['0']


@pytest.mark.parametrize('width',[8,10,12])
def test_model_author_32stage_scalar_exact_and_hugeinteger(width):
    import c108_models as A
    rows=[];targets=[]
    for a,b,y in [(0,0,-900),(0,7,100),(7,0,200),(7,7,1600)]:
        rows.extend([[a,b,a]+[3]*(width-3)]*100);targets.extend([y+10**30]*100)
    own=M.fit(rows,targets);author=A.fit_integer(np.asarray(rows,np.uint8),targets)
    for key in ('f0','n','stages','min_leaf','trees'):
        assert own[key]==author[key]
    for l,r in zip(own['trace'],author['trace']):
        assert {k:v for k,v in l.items() if k!='sum'}==r
    assert M.predict(own,rows)==A.predict_integer(author,np.asarray(rows,np.uint8))


@pytest.mark.parametrize('entry,keep,exit',[(4,10,6),(4,10,8),(4,10,10),(2,8,7)])
def test_teacher_author_pair_whole_exact(entry,keep,exit):
    import c108_teacher as A
    raw,calendar,rates=teacher_fixture();source=T.prepare(raw,calendar,rates)
    own=T.campaign(source,entry,keep);pair=T.paired(source,own,exit)
    author=A.unit_values(raw,calendar,rates,entry,keep)
    apair=A.paired_values(raw,calendar,rates,entry,keep,exit,parent=author)
    for key in ('N','D','rf_cost','y_exc','label_end'):
        assert author[key]==own[key]
    for key in ('y_cont','ticks','label_end'):
        assert apair[key]==pair[key]
    assert apair['y_exit']==pair['exit']['y_exc']


@pytest.mark.parametrize('mutation',['doublefee','wrongrf','entrydayreset'])
def test_teacher_actual_author_cash_mutation_is_caught(monkeypatch,mutation):
    import c108_teacher as A
    raw,calendar,rates=teacher_fixture();own=T.campaign(T.prepare(raw,calendar,rates),4,10)
    original=A.daily_unit
    def mutant(*args,**kwargs):
        daily=original(*args,**kwargs).copy()
        if mutation=='doublefee':daily['net']-=daily['fee']
        elif mutation=='wrongrf':daily['eksp']=0.
        else:daily.iloc[-1,daily.columns.get_loc('eksp')]=.5
        return daily
    monkeypatch.setattr(A,'daily_unit',mutant)
    wrong=A.unit_values(raw,calendar,rates,4,10)
    with pytest.raises(AssertionError):
        assert wrong['y_exc']==own['y_exc']


@pytest.mark.parametrize('head,kind',[('M1','M1'),('N','BASE'),('CONT','CONT')])
def test_model_author_edges_equal_oracle(head,kind):
    import c108_models as A
    values=[]
    for i,edges in enumerate(M.EDGES[head]):
        for edge in edges:
            for value in (np.nextafter(edge,-np.inf),edge,np.nextafter(edge,np.inf)):
                row=[0.]*len(M.EDGES[head]);row[i]=value;values.append(row)
    assert A.bin_features(values,kind).tolist()==M.bins(values,head)


def test_model_actual_author_rounding_mutation_caught(monkeypatch):
    import c108_models as A
    monkeypatch.setattr(A,'round_even_ratio',lambda n,d:math.floor(n/d+.5))
    with pytest.raises(AssertionError):
        assert A.round_even_ratio(1,2)==M.even(1,2)


def test_causal_author_training_invalid_not_drop_and_m2_same_ids():
    import c108_training as A
    from c107_independent_fixtures import training_fixture
    frame=training_fixture('S5-2',1000);frame['N']=.002;frame['D']=1.
    left=A.fit_year(frame,'S5-2',2015,'nominal');right=A.fit_year(frame,'S5-2',2015,'duration')
    assert left['valid'] and right['valid'] and left['selected_ids']==right['selected_ids']
    frame.loc[10,'N']=math.nan
    bad=A.fit_year(frame,'S5-2',2015,'nominal')
    assert not bad['valid'] and bad['n']==1000 and bad['reason']=='nonfinite_selected_train'


def test_causal_author_pointwise_snapshot_current_time():
    import c108_context as A
    from c108_independent_features import prepare,at_time
    from c108_independent_fixtures import positive_market
    market=positive_market();context=A.prepare_market(market['bary']);own=prepare(market['bary'])
    stamp=pd.Timestamp('2015-01-05 13:00')
    rows=A.snapshot(context,stamp);expected=at_time(own,stamp)
    for ticker,row in rows.items():
        assert row['ready']==expected[ticker]['ready']
        assert row['features']==expected[ticker]['features']


@pytest.fixture(scope='module')
def small_saved(tmp_path_factory):
    from c108_independent_fixtures import callbacks
    from c108_independent_pipeline import central_result
    from c108_independent_saved import write_run
    out=tmp_path_factory.mktemp('c108_saved')/'out'
    answer=write_run(callbacks(central_result),out,dict(synthetic=True))
    return out,answer


def test_saved_own14views8calls_nohistory(small_saved):
    out,answer=small_saved
    assert answer['actual_calls']==8 and answer['views']==14
    assert answer['historical_computation'] is False
    from c108_independent_archive import load_saved_views
    assert len(load_saved_views(out))==14


def test_saved_existing_out_guard_before_callbacks(small_saved):
    from c108_independent_saved import write_run,CALLS
    out,_=small_saved;called=[]
    callbacks={n:lambda:called.append(1) for n in CALLS}
    before=(out/'result.json').read_bytes()
    with pytest.raises(FileExistsError):write_run(callbacks,out,dict(synthetic=True))
    assert not called and (out/'result.json').read_bytes()==before


@pytest.mark.parametrize('error',[ValueError('badfinance'),KeyboardInterrupt()])
def test_saved_error_interrupt_durable_start_and_no_swallow(tmp_path,error):
    import json
    from c108_independent_saved import write_run,CALLS
    out=tmp_path/'out'
    def fail():
        events=[json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert len(events)==1 and events[0]['status']=='START'
        raise error
    with pytest.raises(type(error)):write_run({n:fail for n in CALLS},out,dict(synthetic=True))
    events=[json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines()]
    assert len(events)==2 and events[1]['status']==('ERROR' if isinstance(error,ValueError) else 'INTERRUPTED')
    assert (out/'S5-1/failure.json').exists() and not (out/'result.json').exists()


@pytest.mark.parametrize('field',['open','high','low','close','volume'])
def test_causal_future_raw_mutation_preserves_snapshot(field):
    import c108_context as A
    from c108_independent_features import prepare,at_time
    from c108_independent_fixtures import positive_market
    market=positive_market();stamp=pd.Timestamp('2015-01-05 13:00')
    before=A.snapshot(A.prepare_market(market['bary']),stamp)
    own=at_time(prepare(market['bary']),stamp)
    mutated=copy.deepcopy(market)
    for raw in mutated['bary'].values():raw.loc[raw.vremya>=stamp,field]*=7
    after=A.snapshot(A.prepare_market(mutated['bary']),stamp)
    for ticker in before:
        assert before[ticker]['features']==after[ticker]['features']==own[ticker]['features']


def test_causal_current_hour_not_noon_and_no_relative_center():
    import c108_context as A
    from c108_independent_fixtures import positive_market
    market=positive_market();context=A.prepare_market(market['bary'])
    noon=A.snapshot(context,pd.Timestamp('2015-01-05 12:00'))
    hour=A.snapshot(context,pd.Timestamp('2015-01-05 13:00'))
    assert noon['T00']['features']!=hour['T00']['features']
    assert noon['T00']['features'][0]!=0
    assert noon['T00']['features'][0]==noon['T01']['features'][0]


def test_causal_wrong_annual_equal_cutoff_actual_mutation(monkeypatch):
    import c108_training as A
    from c107_independent_fixtures import training_fixture
    frame=training_fixture('S5-3',1000);future=frame.iloc[[0]].copy()
    future['sample_id']='future';future['label_end']=pd.Timestamp('2015-01-01');frame=pd.concat([frame,future],ignore_index=True)
    correct=A.fit_year(frame,'S5-3',2015,'fresh');assert correct['n']==1000
    original=A.selected_samples
    monkeypatch.setattr(A,'selected_samples',lambda samples,name,cutoff,head=None:original(samples,name,cutoff+pd.Timedelta(nanoseconds=1),head))
    wrong=A.fit_year(frame,'S5-3',2015,'fresh')
    with pytest.raises(AssertionError):assert wrong['selected_ids']==correct['selected_ids']


@pytest.mark.parametrize('target,head',[(-.5e-8,'FRESH'),(1.5e-8,'FRESH'),(.5e-6,'D'),(1.5e-6,'D')])
def test_model_target_tick_half_even_duration_units(target,head):
    import c108_models as A
    delta=1e-6 if head=='D' else 1e-8
    assert M.ticks(target,head)==A.target_ticks([target],delta)[0]==round(target/delta)


def test_model_author_exact_m1_m2_score_and_missing_rate():
    import c108_execution as A
    import c108_models as AM
    def fit(value,width=8):
        return dict(valid=True,model=AM.fit_integer(np.zeros((1000,width),np.uint8),[value]*1000))
    row=dict(ready=True,A=1.,C=64.,signal_time=pd.Timestamp('2015-01-05 12:00'),**{f'x{i}':0. for i in range(8)})
    assert not A.entry_score(row,{'scaled':fit(9600000,10)},'S5-1',pd.Series(dtype=float),150000)['selected']
    assert A.entry_score(row,{'scaled':fit(9600001,10)},'S5-1',pd.Series(dtype=float),150000)['selected']
    heads={'nominal':fit(160000),'duration':fit(1000000)}
    rates=pd.Series(.0365,index=[pd.Timestamp('2015-01-04')])
    assert not A.entry_score(row,heads,'S5-2',rates,150000)['selected']
    assert not A.entry_score(row,heads,'S5-2',pd.Series(dtype=float),150000)['selected']


@pytest.mark.parametrize('v0,missing',[(True,False),(False,True)])
def test_causal_missing_v0_no_own_event_but_peer_can_be_ready(v0,missing):
    import c108_context as A
    from c108_independent_fixtures import positive_market
    market=positive_market();raw=market['bary']['T00'];stamp=pd.Timestamp('2015-01-05 11:50')
    if v0:raw.loc[raw.vremya==stamp,'volume']=0.
    else:market['bary']['T00']=raw.loc[raw.vremya!=stamp].reset_index(drop=True)
    rows=A.snapshot(A.prepare_market(market['bary']),stamp+pd.Timedelta(minutes=10))
    assert not rows['T00']['ready'] and rows['T01']['ready']
    assert 'T00' in rows['T01']['peer_ids']


@pytest.mark.parametrize('which',['run','proof_guard','historical_body'])
def test_saved_author_history_unconditionally_forbidden_before_io(tmp_path,which):
    import c108_reproduce as A
    out=tmp_path/'must_not_exist'
    with pytest.raises(PermissionError):
        if which=='run':A.run(out,'ROOT_GO_C108_fake',tmp_path/'no_proof.json')
        elif which=='proof_guard':A.proof_guard('ROOT_GO_C108_fake',tmp_path/'no_proof.json')
        else:A.historical_body(None,None)
    assert not out.exists()


def test_saved_own_history_unconditionally_forbidden(tmp_path):
    from c108_independent_run import run
    with pytest.raises(PermissionError):run(tmp_path/'out')
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('mutation',['extra_root','extra_callback','extra_view','position_bounds','bar_hole','source_provenance'])
def test_saved_own_actual_corruption_resealed_failclosed(tmp_path,small_saved,mutation):
    import shutil,json
    from c108_independent_fixtures import reseal
    from c108_independent_saved import verify_run
    out=tmp_path/'copy';shutil.copytree(small_saved[0],out)
    if mutation.startswith('extra'):
        path={'extra_root':out,'extra_callback':out/'S5-1','extra_view':out/'S5-1/primary'}[mutation]
        (path/'unregistered').write_text('unexpected')
    elif mutation=='source_provenance':
        (out/'provenance.json').write_text('{"synthetic":false}')
    else:
        path=out/'S5-1/primary/positions.parquet';frame=pd.read_parquet(path)
        if mutation=='position_bounds':frame.loc[0,'position']=2.
        else:frame.loc[0,'bar']=10000
        frame.to_parquet(path,index=False);reseal(out)
    with pytest.raises((ValueError,AssertionError)):verify_run(out)


@pytest.fixture(scope='module')
def both_saved(tmp_path_factory):
    from c108_independent_integration import produce
    return produce(tmp_path_factory.mktemp('c108_both'))


def test_integration_both_roles_14views_real_fit_actions_books(both_saved):
    import json,os
    report=both_saved['report']
    assert report['views_per_role']==14 and report['callbacks_per_role']==8
    assert report['comparison']['status']=='PASS'
    assert set(report['activation'])=={'S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'}
    for row in report['activation'].values():
        assert row['entries']>0 and all(n>=1000 for n in row['support'].values())
        assert all(n==32 for n in row['stages'].values())
    for name in ('S5-3','S6-3'):assert report['activation'][name]['learned_exits']>0
    if 'C108_SYNTHETIC_PROOF_RESULT' in os.environ:
        Path(os.environ['C108_SYNTHETIC_PROOF_RESULT']).write_text(json.dumps(report,sort_keys=True,default=str))


@pytest.mark.parametrize('mutation',['source_id','target_tick','forecast','nofit_pool','trace_rounding'])
def test_integration_saved_semantic_publisher_resealed_caught(tmp_path,both_saved,mutation):
    import shutil
    from c108_independent_fixtures import reseal
    from c108_independent_saved import verify_run
    out=tmp_path/'copy';shutil.copytree(both_saved['own'],out)
    key='model_trace' if mutation=='trace_rounding' else 'model_predictions' if mutation=='forecast' else 'model_selected'
    path=out/('S5-3/primary' if mutation=='trace_rounding' else 'S5-1/primary')/(key+'.parquet');table=pd.read_parquet(path)
    if mutation=='source_id':table.loc[0,'sample_id']='made_up'
    elif mutation=='target_tick':table.loc[0,'target_ticks']=str(int(table.loc[0,'target_ticks'])+1)
    elif mutation=='forecast':table.loc[0,'score_ticks']=str(int(table.loc[0,'score_ticks'])+1)
    elif mutation=='trace_rounding':
        i=next(i for i,v in table.gain_numerator.items() if pd.notna(v) and int(float(v))!=int(v))
        table.loc[i,'gain_numerator']=str(int(float(table.loc[i,'gain_numerator'])))
    else:table=table.iloc[1:].reset_index(drop=True)
    table.to_parquet(path,index=False);reseal(out)
    with pytest.raises((ValueError,AssertionError)):verify_run(out)


@pytest.mark.parametrize('name',['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'])
def test_causal_all6_gap_entry_nextopen_exit_and_book(name):
    import c108_execution as A
    import c108_context as AC
    from c108_independent_execution import execute
    from c108_independent_fixtures import execution_case
    from c108_independent_book import assemble
    market,pop,opps,models,am=execution_case(name)
    own,_=execute(market,pop,models,name)
    author=A.execute(market['bary'],opps,am,name,feature_context=AC.prepare_market(market['bary']),annual_rates=market['stavka'])
    for ticker in market['bary']:
        assert own[ticker]['position'].tolist()==author[ticker]['position'].tolist()==[0.,1.,0.,0.]
        assert author[ticker]['ledger'].fee.tolist()==[.0005,.0005]
    book=assemble(market,{t:r['position'] for t,r in own.items()})
    assert np.allclose(book['dni'].net,np.log(96/97)-.001,rtol=0,atol=1e-14)


def test_causal_actual_samebar_fill_mutation_caught(monkeypatch):
    import c108_execution as A
    from c108_independent_fixtures import execution_case
    market,pop,opps,models,am=execution_case('S5-1')
    original=A.fill
    def mutant(state,array,i,target,reason,signal):
        original(state,array,i,target,reason,signal)
        if target==1:state['position'][i-1]=1.
    monkeypatch.setattr(A,'fill',mutant)
    wrong=A.execute(market['bary'],opps,am,'S5-1',annual_rates=market['stavka'])
    with pytest.raises(AssertionError):assert wrong['T00']['position'].tolist()==[0.,1.,0.,0.]


@pytest.mark.parametrize('day',['2014-12-30','2015-01-05'])
def test_causal_no_2014_inherit_and_unfilled_rightedge(day):
    import c108_execution as A
    from c108_independent_fixtures import execution_case
    market,pop,opps,models,am=execution_case('S5-1',day)
    for ticker,raw in market['bary'].items():market['bary'][ticker]=raw.iloc[:2].copy()
    result=A.execute(market['bary'],opps,am,'S5-1',annual_rates=market['stavka'])
    assert result['T00']['position'].tolist()==([0.,0.] if day.startswith('2014') else [0.,1.])
    if day.startswith('2015'):assert len(result['T00']['ledger'])==1


def test_model_trace_lossless_over64_resealed_rounding_caught(tmp_path):
    from c108_independent_fixtures import trace_fixture
    from c108_independent_saved import verify_trace
    tables,model=trace_fixture();path=tmp_path/'trace.parquet';tables['model_trace'].to_parquet(path,index=False)
    trace=pd.read_parquet(path);verify_trace(trace,'2015:N',model['trace'])
    candidates=[i for i,v in trace.gain_numerator.items() if pd.notna(v) and abs(int(v))>2**63 and int(float(v))!=int(v)]
    assert candidates
    i=candidates[0];trace.loc[i,'gain_numerator']=str(int(float(trace.loc[i,'gain_numerator'])))
    trace.to_parquet(path,index=False)
    with pytest.raises(ValueError):verify_trace(pd.read_parquet(path),'2015:N',model['trace'])


@pytest.mark.parametrize('value,date',[(.5,'2015-01-05'),(2.,'2015-01-05'),(np.nan,'2015-01-05'),(np.inf,'2015-01-05'),(1.,'2014-12-30')])
def test_saved_author_candidate_unit_finite_fresh_guard(value,date):
    from c108_saved import input_arrays
    positions=pd.DataFrame(dict(ticker=[f'T{i:02d}' for i in range(17)],bar=0,vremya=pd.Timestamp(date),position=value))
    with pytest.raises(ValueError):input_arrays({'positions':positions},{'metadata':{}},False)


def test_causal_actual_2022_snapshot_old_cont_and_new_nofit(monkeypatch):
    from c108_independent_fixtures import january_snapshot_check
    january_snapshot_check(monkeypatch)


def test_causal_future_labels_and_rate_preserve_models_actions():
    from c108_independent_fixtures import future_head_check
    future_head_check()


def test_teacher_saved_rf_corruption_is_caught():
    from c108_independent_saved_teacher import verify_teacher
    raw,calendar,rates=teacher_fixture();value=T.campaign(T.prepare(raw,calendar,rates),4,10)
    other=raw.iloc[[0]].copy();other['vremya']=pd.Timestamp('2015-01-03 10:00')
    market=dict(bary={'T00':raw,'T01':other},stavka=rates)
    paper=dict(sample_id='paper',ticker='T00',centre_id='S5-2',status='closed',entry_bar=4,exit_bar=10,
        label_end=value['label_end'],**{k:value[k] for k in ('N','D','rf_cost','y_exc')})
    days=pd.DataFrame(value['days']);days['sample_id']='paper'
    tables=dict(source_calendar=pd.DataFrame({'date':calendar,'cal':[1,1,3,1,2],'annual_rate':rates.to_numpy()}),paper_campaigns=pd.DataFrame([paper]),paper_days=days)
    verify_teacher(market,tables);tables['paper_days'].loc[0,'rf_cost']+=.001
    with pytest.raises(AssertionError):verify_teacher(market,tables)


def test_model_m1_observed_unit_equivariance():
    import c108_models as A
    from c108_execution import entry_score
    fitted=A.fit_integer(np.zeros((1000,10),np.uint8),[9600001]*1000)
    outputs=[]
    for scale in (1.,100.,10000.):
        row=dict(ready=True,A=scale,C=64*scale,**{f'x{i}':0. for i in range(8)})
        outputs.append(entry_score(row,{'scaled':dict(valid=True,model=fitted)},'S5-1',pd.Series(dtype=float),150000))
    assert outputs[0]==outputs[1]==outputs[2] and outputs[0]['selected']


def test_teacher_price_units_preserve_prepared_dividend_return():
    import c108_teacher as A
    raw,calendar,rates=teacher_fixture();scaled=raw.copy()
    for col in ('open','high','low','close'):scaled[col]*=100.
    first=A.unit_values(raw,calendar,rates,4,10);second=A.unit_values(scaled,calendar,rates,4,10)
    assert [first[k] for k in ('N','D','y_exc','ticks')]==[second[k] for k in ('N','D','y_exc','ticks')]
