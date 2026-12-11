"""Independent C109 synthetic-only specification, mutants and saved replay."""
from pathlib import Path
from fractions import Fraction
import copy
import importlib
import sys
import numpy as np
import pandas as pd
import pytest

KRUGI=Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0,str(KRUGI))
import c109_independent_fit as own
import c109_independent_ridge as ridge
import c109_independent_training as training
from c109_independent_fixtures import selected_samples,TICKERS


def author(module):
    return importlib.import_module('c109_'+module)


def tree_case():
    return [[0]*8]*100+[[7]*8]*100,[-4]*100+[4]*100,[1]*100+[3]*100


def compare_trees(actual,expected,rows,module):
    assert actual['f0']==expected['f0']
    assert actual['trees']==expected['trees']
    assert actual['weight_sum']==expected['weight_sum']
    assert list(module.predict_integer(actual,rows))==own.predict_integer(expected,rows)
    fields=('stage','path','count','weight_sum','residual_sum','membership_sha256')
    assert [{k:r[k] for k in fields} for r in actual['trace']]==[
        {k:r[k] for k in fields} for r in expected['trace']]


def test_models_oracle_weighted_knownanswer_and_histogram():
    x,y,w=tree_case();model=own.fit_integer(x,y,weights=w,stages=1)
    assert model['f0']==2 and model['weight_sum']==400
    assert model['trees']==[dict(feature=0,boundary=0,left={'leaf':-2},right={'leaf':0})]
    trace=model['trace'][0]
    assert trace['gain_numerator']==4800 and trace['gain_denominator']==1
    assert own.predict_integer(model,[[0]*8,[7]*8])==[0,2]
    assert own.fit_histogram(x,y,weights=w,stages=1)==model


def test_models_author_exact_weighted_quarter_ties_longintegers():
    module=author('models');x,y,w=tree_case()
    for scale in (1,10**70):
        target=[a*scale for a in y]
        expected=own.fit_integer(x,target,weights=w,stages=3)
        actual=module.fit_integer(np.array(x),target,weights=w,stages=3)
        compare_trees(actual,expected,x,module)
    bad=copy.deepcopy(actual);bad['trees'][0]['boundary']=1
    with pytest.raises(AssertionError):
        compare_trees(bad,expected,x,module)


def test_models_actual_row_minimum_not_weighted_repetitions():
    x=[[0]*8]*99+[[7]*8]*100;y=[-40]*99+[40]*100;w=[10000]*99+[1]*100
    for module in (own,author('models')):
        m=module.fit_integer(x,y,weights=w,stages=2)
        assert all(set(t)=={'leaf'} for t in m['trees'])
    duplicated=[[0]*8]*100+[[7]*8]*100
    assert 'feature' in own.fit_integer(duplicated,[-40]*100+[40]*100,stages=1)['trees'][0]


def test_models_weights_one_and_commonfactor_invariance():
    x=[[i//100%2,i//200%2,0,0,0,0,0,0] for i in range(400)]
    y=[(row[0]*12+row[1]*4-10) for row in x]
    reference=own.fit_integer(x,y,stages=4)
    assert own.fit_integer(x,y,weights=[1]*400,stages=4)==reference
    for module in (own,author('models')):
        scaled=module.fit_integer(x,y,weights=[8]*400,stages=4)
        assert scaled['f0']==reference['f0'] and scaled['trees']==reference['trees']
    assert len(own.fit_integer([[0]*8]*200,[7]*200)['trees'])==32
    assert own.fit_integer([[0]*8]*200,[7]*200)['trees']==[{'leaf':0}]*32


@pytest.mark.parametrize('bad',[0,-1,True,.5])
def test_models_reject_invalid_weights_and_bins(bad):
    for module in (own,author('models')):
        with pytest.raises((TypeError,ValueError)):
            module.fit_integer([[0]*8],[1],weights=[bad])
        with pytest.raises((TypeError,ValueError)):
            module.fit_integer([[256]*8],[1])


def test_models_oracle_ridge_exact_intercept_penalty_knownanswer():
    x=[[0]+[3]*7,[7]+[3]*7];y=[-10,18]
    m=ridge.fit_ridge(x,y);beta=[Fraction(int(n),int(d)) for n,d in m['coefficients']]
    assert beta==[Fraction(4),Fraction(98,53)]+[Fraction(0)]*7
    assert ridge.predict_fraction(m,x)==[Fraction(-474,53),Fraction(898,53)]
    assert ridge.predict_ridge(m,x)==[-9,17]
    constant=ridge.fit_ridge([[0]*8]*4,[7]*4)
    assert constant['coefficients']==[['7','1']]+[['0','1']]*8


def test_models_author_ridge_exact_solution_and_mutant():
    module=author('ridge');x=[[i%8,(i//8)%8]+[3]*6 for i in range(64)]
    y=[10**40+(i%7-3)*10**38 for i in range(64)]
    expected=ridge.fit_ridge(x,y);actual=module.fit_ridge(x,y)
    assert actual['coefficients']==expected['coefficients']
    assert actual['matrix']==expected['matrix'] and actual['rhs']==expected['rhs']
    assert list(module.predict_ridge(actual,x))==ridge.predict_ridge(expected,x)
    mutant=copy.deepcopy(actual);mutant['coefficients'][0][0]=str(int(mutant['coefficients'][0][0])+1)
    with pytest.raises(AssertionError):
        assert mutant['coefficients']==expected['coefficients']


def test_causal_block_halving_exact_edges_no_future_weight_clock():
    cutoff=pd.Timestamp('2022-01-01')
    rows=[dict(signal_time=cutoff-pd.Timedelta(days=d)) for d in (729,730,731,1460)]
    assert training.vintage_weights(rows,cutoff)==[4,2,2,1]
    assert training.vintage_weights([],cutoff)==[]
    assert training.vintage_weights(rows,cutoff,365)==[8,4,4,1]


def compare_bundle(actual,expected):
    for field in ('year','fit_cutoff','group','valid','reason','n','selected_ids','model_id'):
        assert actual[field]==expected[field]
    if expected['valid']:
        for key in expected['models']:
            assert training.scientific(actual['models'][key])==training.scientific(expected['models'][key])


def test_causal_strict_jan_july_sameids_and_latecallback():
    samples=selected_samples('S5-2',999)
    extra=selected_samples('S5-2',3,signal='2015-03-01',label='2015-06-30')
    extra['sample_id']=['JulyOnly','JulyEquality','JanEquality']
    extra['label_end']=[pd.Timestamp('2015-06-30'),pd.Timestamp('2015-07-01'),pd.Timestamp('2015-01-01')]
    extra.loc[2,'signal_time']=pd.Timestamp('2014-12-30')
    samples=pd.concat([samples,extra],ignore_index=True)
    observed=[pd.Timestamp('2015-08-03 10:00')]
    own_schedule=training.train_schedule(samples,'S5-2',[2015],observed_times=observed)
    theirs=author('training').train_schedule(samples,'S5-2',[2015],observed_times=observed)
    assert [b['reason'] for b in own_schedule]==['cold_train','valid']
    assert own_schedule[0]['n']==999 and own_schedule[1]['n']==1001
    assert 'JanEquality' not in own_schedule[0]['selected_ids']
    assert 'JulyEquality' not in own_schedule[1]['selected_ids']
    assert own_schedule[0]['request_time']==own_schedule[1]['request_time']==observed[0]
    for actual,expected in zip(theirs,own_schedule):
        compare_bundle(actual,expected)
    assert training.bundle_at(own_schedule,observed[0])['fit_cutoff']==pd.Timestamp('2015-07-01')


@pytest.mark.parametrize('badcolumn,badvalue',[('x0',np.nan),('y_exc',np.inf),('U',.25)])
def test_causal_invalid_selected_before_cold_no_july_rescue(badcolumn,badvalue):
    samples=selected_samples('S5-2',999)
    samples[badcolumn]=samples[badcolumn].astype(object)
    samples.loc[0,badcolumn]=badvalue
    for module in (training,author('training')):
        result=module.train_schedule(samples,'S5-2',[2015],observed_times=[pd.Timestamp('2015-07-02')])
        assert len(result)==1 and result[0]['reason']=='invalid_selected'
    overflow=selected_samples('S5-2',999);overflow.loc[0,'y_exc']=1e308
    with pytest.raises((ValueError,OverflowError,FloatingPointError)):
        training.fit_cutoff(overflow,'S5-2',pd.Timestamp('2015-01-01'))


def test_causal_jan_valid_never_reweights_july_julcold_no_retry():
    samples=selected_samples()
    for module in (training,author('training')):
        fit=module.train_schedule(samples,'S5-1',[2015],observed_times=pd.to_datetime(['2015-01-02','2015-07-02']))
        assert len(fit)==1 and fit[0]['valid']
        cold=module.train_schedule(samples.iloc[:999],'S5-1',[2015],observed_times=pd.to_datetime(['2015-01-02','2015-08-03','2015-12-30']))
        assert len(cold)==2 and all(r['reason']=='cold_train' for r in cold)
        absent=module.train_schedule(samples,'S5-1',[2016],observed_times=[pd.Timestamp('2015-01-02')])
        assert len(absent)==1 and absent[0]['reason']=='not_requested' and absent[0]['models']['return'] is None


def test_causal_ridge_excluded_group_mutation_and_synthetic2022():
    samples=selected_samples('S6-3',1700)
    changed=samples.copy();changed.loc[changed.ticker.isin(training.GROUPS[0]),'y_exc']=np.nan
    for module in (training,author('training')):
        initial=module.fit_cutoff(samples,'S6-3',pd.Timestamp('2022-01-01'),group=0)
        mutated=module.fit_cutoff(changed,'S6-3',pd.Timestamp('2022-01-01'),group=0)
        assert initial['valid'] and initial['model_id']==mutated['model_id']
        assert not set(initial['selected_ids'])&set(samples.loc[samples.ticker.isin(training.GROUPS[0]),'sample_id'])
    compare_bundle(author('training').fit_cutoff(samples,'S6-3',pd.Timestamp('2022-01-01'),group=0),
                   training.fit_cutoff(samples,'S6-3',pd.Timestamp('2022-01-01'),group=0))


def test_causal_teacher_activezero_inactive_and_own_fullwindow():
    from c109_independent_teacher import utility,unit_excess,reference_excess
    from c107_independent_fixtures import teacher_fixture
    values=utility([dict(net=0.,eksp=1.),dict(net=-1.,eksp=1.),dict(net=1.,eksp=1.),dict(net=0.,eksp=0.)])
    assert [r['u'] for r in values]==[-1,-1,1,0]
    raw,calendar,rates=teacher_fixture()
    expected=reference_excess(raw,calendar,rates,3,6)
    window=unit_excess(raw,calendar,rates,3,6)
    actual=author('teacher').unit_excess(raw,calendar,rates,3,6)
    assert actual['U']==window['U']==expected['U']
    assert actual['U_ticks']==expected['U_ticks']
    for field in ('ticks','nominal','rf_cost','y_exc','label_end'):
        assert actual[field]==pytest.approx(expected[field]) if field!='label_end' else actual[field]==expected[field]
    assert window['days'].equals(expected['days'])
    assert not expected['days'].loc[expected['days'].den==pd.Timestamp('2015-01-03'),'active'].iloc[0]


def test_causal_nominal_activezero_U_against_main_I_P_masks():
    from c109_independent_teacher import unit_excess
    from c107_independent_fixtures import teacher_fixture
    sys.path.insert(0,str(KRUGI.parents[3]/'scripts/diap'))
    import c_ispolnenie as I
    import c_pokazateli as P
    raw,calendar,rates=teacher_fixture()
    zero=raw.iloc[[0]].copy();zero['vremya']=pd.Timestamp('2015-01-03 10:00');zero['div']=0.
    raw=pd.concat([raw,zero],ignore_index=True).sort_values('vremya').reset_index(drop=True)
    raw['den']=pd.DatetimeIndex(raw.vremya).normalize()
    result=unit_excess(raw,calendar,rates,3,7)
    position=np.zeros(len(raw));position[3:7]=1
    canonical=I.v_dni(raw,position).assign(ticker='AFLT')
    day=canonical.loc[canonical.den==pd.Timestamp('2015-01-03')].iloc[0]
    assert day.net==0 and day.eksp==1
    active=canonical.eksp>0;wins=(canonical.net>0)&active
    assert result['U']==int(2*wins.sum()-active.sum())==-1
    ratio=P.po_bumagam(canonical,(calendar.min(),calendar.max()),['AFLT']).iloc[0]
    assert ratio.dolya_pribylnyh_dnej_pct==pytest.approx(100/3)
    assert result['U']!=ratio.dolya_pribylnyh_dnej_pct
    other=[pd.DataFrame(dict(den=calendar,net=0.,eksp=0.,vhody=0,ticker=t)) for t in TICKERS if t!='AFLT']
    all_days=pd.concat([canonical,*other],ignore_index=True)
    rp=P.ryad_portfelya(all_days,rates,(calendar.min(),calendar.max()),TICKERS)
    assert float(rp.excess.sum())*17==pytest.approx(result['y_exc'],abs=1e-14)


@pytest.mark.parametrize('name',[f'S{s}-{m}' for s in (5,6) for m in (1,2,3)])
def test_execution_all_six_genuine_corefit_gap_nextbar_fees(name):
    from c109_independent_fixtures import execution_case
    from c109_independent_execution import execute
    frames,opps,schedule=execution_case(name)
    expected=execute(frames,opps,schedule,name)
    actual=author('execution').execute(frames,opps,schedule,name)
    for ticker in frames:
        assert expected[ticker]['position'].tolist()==[0.,1.,0.,0.]
        assert np.array_equal(actual[ticker]['position'],expected[ticker]['position'])
        assert expected[ticker]['ledger'].fee.sum()==.001
        assert actual[ticker]['ledger'].fee.sum()==.001
        campaign=expected[ticker]['campaigns'].iloc[0]
        assert campaign.fit_cutoff==pd.Timestamp('2015-01-01')
        assert actual[ticker]['campaigns'].iloc[0].model_id==campaign.model_id
        heads=2 if name.endswith('-2') else 1
        assert len(actual[ticker]['model_predictions'])==heads
    if name=='S5-1':
        from c109_independent_book import assemble
        market=dict(bary=frames,bumagi=TICKERS,stavka=pd.Series(0.,index=[opps.day.iloc[0]]))
        tables=assemble(market,{t:r['position'] for t,r in expected.items()})
        assert tables['dni'].net.sum()/17==pytest.approx(np.log(96/97)-.001,abs=1e-14)


def test_execution_div_partial_portfolio_no_reweight_and_prediction_inventory():
    from c109_independent_fixtures import execution_case
    from c109_independent_execution import execute
    frames,opps,schedule=execution_case('S5-2')
    bans={TICKERS[0]:{opps.day.iloc[0]}}
    for module in (importlib.import_module('c109_independent_execution'),author('execution')):
        actual=module.execute(frames,opps,schedule,'S5-2',div_bans=bans)
        assert actual[TICKERS[0]]['position'].sum()==0
        assert sum(r['position'][1] for r in actual.values())/17==16/17
        assert sum(len(r['model_predictions']) for r in actual.values())==34
    changed=opps.copy();changed['eligible']=False
    actual=execute(frames,changed,schedule,'S5-2')
    assert sum(r['position'].sum() for r in actual.values())==0
    assert sum(len(r['model_predictions']) for r in actual.values())==34


def test_execution_lossless_arbitrary_int_evidence_before_dataframe(tmp_path):
    from c109_independent_tables import model_tables,parse_decimal,typed
    samples=selected_samples();bundle=training.fit_cutoff(samples,'S5-1',pd.Timestamp('2015-01-01'))
    bundle['request_time']=pd.Timestamp('2015-01-02')
    x,y,w=tree_case();large=[v*10**40+(i%3) for i,v in enumerate(y)]
    bundle['models']['return']=own.fit_integer(x,large,weights=w,stages=2)
    tables=model_tables([bundle],samples)
    core=bundle['models']['return']['trace']
    frame=typed(tables['model_trace']);path=tmp_path/'trace.parquet';frame.to_parquet(path,index=False)
    restored=pd.read_parquet(path)
    for saved,node in zip(restored.to_dict('records'),core):
        for field in ('weight_sum','residual_sum','gain_numerator','gain_denominator','leaf'):
            if field in node:
                assert parse_decimal(saved[field])==node[field]
    assert any(abs(parse_decimal(x))>2**63 for x in restored.residual_sum)
    with pytest.raises(ValueError):
        parse_decimal(float(restored.gain_numerator.dropna().iloc[0]))
    with pytest.raises(ValueError):
        parse_decimal('01')


def test_execution_small_nofit_pipeline_full_evidence():
    from c109_independent_pipeline import central_result
    from c109_independent_fixtures import execution_case
    from c109_independent_saved import verify_candidate
    from c109_independent_stage import _selected_inputs
    frames,opps,schedule=execution_case('S5-1')
    market=dict(bary=frames,bumagi=TICKERS,stavka=pd.Series(0.,index=[opps.day.iloc[0]]))
    for pipeline in (central_result,author('pipeline').central_result):
        value=pipeline(market,'S5-1',years=[2015]);view=value['views']['primary'];tables=view['tables']
        assert not tables['positions'].position.any()
        assert tables['model_fits'].reason.tolist()==['cold_train']
        _selected_inputs(tables,view['metadata'])
        assert verify_candidate(tables,'S5-1',policy_years=[2015])['fit_calls']==0


def test_execution_small_production8_14_lifecycle_and_saved_only(tmp_path):
    from c109_independent_fixtures import callbacks,lifecycle_provenance
    import c109_independent_stage as stage
    import c109_independent_pipeline as pipeline
    out=tmp_path/'small-nofit'
    stage.run_stage(out,callbacks(pipeline.central_result),lifecycle_provenance())
    assert stage.verify(out)['views']==14
    assert author('reproduce').verify_artifacts(out)['semantics']['status']=='PASS'
    with pytest.raises(FileExistsError):
        stage.run_stage(out,callbacks(pipeline.central_result),lifecycle_provenance())


@pytest.mark.parametrize('kind',['quarter','weighted_minleaf','tie','float_gain'])
def test_models_actual_source_mutants(tmp_path,kind):
    from c109_independent_mutations import model_mutant
    model_mutant(tmp_path,kind)


@pytest.mark.parametrize('month',[1,7])
def test_causal_actual_source_strict_cutoff_mutants(tmp_path,month):
    from c109_independent_mutations import cutoff_mutant
    cutoff_mutant(tmp_path,month)


def test_causal_actual_source_U_zero_and_ridge_lambda_mutants(tmp_path):
    from c109_independent_mutations import utility_mutant,ridge_mutant
    utility_mutant(tmp_path);ridge_mutant(tmp_path)


def test_execution_actual_source_fee_mutant(tmp_path):
    from c109_independent_mutations import fee_mutant
    fee_mutant(tmp_path)


@pytest.fixture(scope='module')
def rich_outputs(tmp_path_factory):
    from c109_independent_checks import rich_wave
    return rich_wave(tmp_path_factory.mktemp('c109_genuine'))


def test_production_genuine_all6_both8_14(rich_outputs):
    assert set(rich_outputs)=={'author','independent'}


def test_production_generated_cold_july_all6_both(tmp_path):
    from c109_independent_checks import cold_wave
    cold_wave(tmp_path)


def test_production_saved_only_no_hidden_markets_fit_strategy(monkeypatch,rich_outputs):
    from c109_independent_checks import saved_no_hidden_calls
    saved_no_hidden_calls(monkeypatch,rich_outputs)


@pytest.mark.parametrize('kind',['trace_float','trace_delete','missing_predictions','stale_snapshot',
    'U_mask','ridge_fraction','coherent_feature','foreign_ID'])
def test_production_real_resealed_semantic_corruption(tmp_path,rich_outputs,kind):
    from c109_independent_checks import resealed_case
    resealed_case(tmp_path,rich_outputs,kind)


def test_execution_partial_lifecycle_no_success_repair(tmp_path):
    from c109_independent_checks import check_small_lifecycle_errors
    check_small_lifecycle_errors(tmp_path)


def test_execution_cli_guard_before_ETL_and_durableBOOT(tmp_path,monkeypatch):
    from c109_independent_checks import cli_guard
    cli_guard(tmp_path,monkeypatch)


def test_execution_both_role_real_archive_protocol_wiring_mock(tmp_path,monkeypatch):
    from c109_independent_checks import archive_protocol
    archive_protocol(tmp_path,monkeypatch)


@pytest.mark.parametrize('invalid',[False,True])
def test_execution_fake2022_crossyear_July_snapshot_immutable(invalid):
    from c109_independent_checks import crossing_year_snapshot
    crossing_year_snapshot(invalid)


def test_causal_future_prices_labels_entity_order_prefix():
    from c109_independent_checks import causal_future_prefix
    causal_future_prefix()


@pytest.mark.parametrize('kind',['decisions_drop','wrong_phase','false_P','false_bins','unexecuted_zero_label'])
def test_execution_own_saved_missing_and_false_warmup_evidence(tmp_path,kind):
    from c109_independent_pipeline import central_result
    from c109_independent_fixtures import small_market
    from c109_independent_saved import verify_candidate
    tables=central_result(small_market(),'S5-1',years=[2015])['views']['primary']['tables']
    assert verify_candidate(tables,'S5-1',policy_years=[2015])['status']=='PASS'
    if kind=='decisions_drop':
        tables['decisions']=tables['decisions'].iloc[:0].copy()
    elif kind=='wrong_phase':
        tables['decisions']['phase']='FOREIGN'
    elif kind=='false_P':
        for key in ('opportunities','paper_campaigns'):
            tables[key].loc[0,'P']=999.
    elif kind=='false_bins':
        for key in ('opportunities','paper_campaigns'):
            tables[key].loc[0,'b0']=0
    else:
        tables['paper_campaigns'].loc[0,'y_exc']=0.
    with pytest.raises(ValueError):
        verify_candidate(tables,'S5-1',policy_years=[2015])


@pytest.mark.parametrize('scenario',['valid','cold','invalid'])
def test_models_full_positive_schema_both_readers(tmp_path,scenario):
    from c109_independent_preflight import schema_preflight
    schema_preflight(tmp_path,scenario)


def test_models_lossless_huge_arithmetic_schema():
    from c109_independent_preflight import huge_arithmetic
    huge_arithmetic()
