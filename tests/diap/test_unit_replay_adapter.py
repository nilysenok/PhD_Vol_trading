"""Independent fixed-replay synthetic oracles; never read market data."""
import importlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'docs/plany/diap/krugi'))
import unit_replay_oracle as own


def previous_fixture(round_,name):
    path=ROOT/f'tests/diap/test_c{round_}_research.py'
    spec=importlib.util.spec_from_file_location(f'_replay_fixture_{round_}',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    answer=module.fixture(name)
    b,idx=answer[0],np.asarray(answer[1])
    if round_==100 and name=='S6-2':
        # Original fixture's first event10:40 correctly cannot enter. Move
        # the shock to11:00 so this fresh-entry fixture has a known fill.
        b.loc[idx[2],'volume']=10.
        b.loc[idx[6],'volume']=100.
        b.loc[idx[7],'close']=9.
        b.loc[idx[8],['high','close']]=[12.,11.]
    return b,idx


def shift_target_to_2015(b,idx):
    b=b.copy();offset=pd.Timestamp('2015-01-05')-b.vremya.iloc[idx[0]].normalize()
    b['vremya']+=offset
    return b


@pytest.mark.parametrize('rule',own.IDS)
def test_all18_fresh_known_events_without_2014_positions(rule):
    round_,name=rule.split(':');b,idx=previous_fixture(int(round_[1:]),name)
    b=shift_target_to_2015(b,idx);result=own.positions(b,rule)
    assert not result['position'][b.vremya<pd.Timestamp('2015-01-01')].any()
    entry_offset=8 if rule=='C100:S6-1' else 9 if rule=='C100:S6-2' else 7
    assert result['position'][idx[entry_offset]]>0
    assert np.all((result['position']>=0)&(result['position']<=1))


def test_exact_fixed18_no_subset8():
    assert len(own.IDS)==len(set(own.IDS))==18
    assert [sum(x.startswith(f'C{r}:') for x in own.IDS) for r in (100,101,102)]==[6,6,6]


def test_legacy_cut_discards_whole_partial_inherited_series_then_allows_fresh():
    t=pd.to_datetime(['2014-12-18','2015-01-20','2015-01-21','2015-01-22','2015-01-23'])
    p=np.array([1.,.5,.25,0.,.75])
    np.testing.assert_array_equal(own.causal_cut(p,t),[0,0,0,0,.75])
    bad=np.where(t>=own.START,p,0)
    assert not np.array_equal(bad,own.causal_cut(p,t))


def test_known_book_partial_gap_dividend_and_one_campaign():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2015-01-02 11:00','2015-01-02 11:10','2015-01-02 11:20','2015-01-05 10:00','2015-01-05 10:10']),
        'open':[100.,100.,110.,133.1,146.41],'close':[100.,110.,121.,146.41,146.41],
        'div':[0.,0.,0.,.1,0.]})
    p=np.array([0.,1/3,2/3,1/3,0.]);days,trades=own.book(b,p,'T')
    expected=2*np.log(1.1)+(2/3)*.87*.1-.0005*4/3
    assert days.net.sum()==pytest.approx(expected)
    assert days.komissiya.sum()==pytest.approx(.0005*4/3)
    assert days.oborot.sum()==pytest.approx(4/3)
    assert len(trades)==1 and trades.rezultat.sum()==pytest.approx(expected)


def test_unit_adapter_prefix_turnover_dividend_and_economic_gap():
    U=importlib.import_module('c103_units')
    b=pd.DataFrame({'vremya':pd.to_datetime(['2014-12-18','2015-01-20']),
        'open':[.0071,.78],'high':[.0072,.79],'low':[.007,.74],
        'close':[.0071,.76],'volume':np.array([1000,20],dtype='int64')})
    normalized=U.adjust_bars(b,'IRAO')
    pd.testing.assert_frame_equal(normalized.iloc[:1],b.iloc[:1],check_exact=True)
    np.testing.assert_allclose(normalized.close*normalized.volume,b.close*b.volume)
    assert normalized.open.iloc[1]/normalized.close.iloc[0]==pytest.approx(.78/100/.0071)
    assert normalized.open.iloc[1]/normalized.close.iloc[0]<2
    d=pd.DataFrame({'ticker':['IRAO'],'last_cum':[pd.Timestamp('2016-01-01')],'dps':[.1]})
    assert U.adjust_dividends(d).dps.iloc[0]/normalized.close.iloc[1]==pytest.approx(.1/.76)


@pytest.mark.parametrize('rule',own.IDS)
def test_future_corruption_keeps_prior_fresh_positions(rule):
    round_,name=rule.split(':');b,idx=previous_fixture(int(round_[1:]),name)
    b=shift_target_to_2015(b,idx);first=own.positions(b,rule)
    broken=b.copy();cut=idx[9]
    broken.loc[cut:,['open','high','low','close']]*=7
    broken.loc[cut:,'volume']*=11
    np.testing.assert_array_equal(first['position'][:cut],own.positions(broken,rule)['position'][:cut])


def test_best5_removes_whole_partial_campaign_on_exit_date():
    days=pd.DataFrame({'ticker':['T','T'],'den':pd.to_datetime(['2015-01-02','2015-01-05']),
        'net':[.2,.1],'eksp':[.5,.25]})
    trades=pd.DataFrame({'ticker':['T'],'vhod':[pd.Timestamp('2015-01-02')],
        'vyhod':[pd.Timestamp('2015-01-05')],'rezultat':[.3]})
    changed,k=own.remove_best(days,trades)
    assert k==1
    np.testing.assert_allclose(changed.net,[.2,-.2])
    np.testing.assert_array_equal(changed.eksp,days.eksp)


def adapter():
    return importlib.import_module('unit_replay_adapter')


@pytest.mark.parametrize('rule',own.IDS)
def test_author_all18_against_independent_fresh_oracle(rule):
    round_,name=rule.split(':');b,idx=previous_fixture(int(round_[1:]),name)
    b=shift_target_to_2015(b,idx)
    expected=own.positions(b,rule);actual=adapter().centre(b,rule)
    np.testing.assert_allclose(actual['position'],expected['position'],atol=1e-14,rtol=0)
    if actual['signal'] is not None:
        np.testing.assert_array_equal(actual['signal'],expected['events'])
    if not actual['ledger'].empty:
        for column in ('bar','old_x','x','delta_x','fee'):
            np.testing.assert_allclose(actual['ledger'][column],expected['ledger'][column],atol=1e-14,rtol=0)


@pytest.mark.parametrize('rule',own.IDS)
def test_author_future_corruption_keeps_prior_paths(rule):
    round_,name=rule.split(':');b,idx=previous_fixture(int(round_[1:]),name)
    b=shift_target_to_2015(b,idx);first=adapter().centre(b,rule)
    broken=b.copy();cut=idx[9]
    broken.loc[cut:,['open','high','low','close']]*=13
    broken.loc[cut:,'volume']*=17
    np.testing.assert_array_equal(first['position'][:cut],adapter().centre(broken,rule)['position'][:cut])


def test_author_fresh2015_not_postmasked_virtual_campaign():
    b,idx=previous_fixture(102,'S5-1')
    offset=pd.Timestamp('2014-12-31')-b.vremya.iloc[idx[0]].normalize()
    b['vremya']+=offset
    # Arm an actual2014 campaign and keep it open into2015. The fresh
    # adapter must ignore it and respond to the distinct2015 event.
    b.loc[idx[7]:,['high','low','close']]=[11.,9.,10.]
    next_day=b.vremya.dt.normalize()==pd.Timestamp('2015-01-01')
    ii=np.flatnonzero(next_day)
    b.loc[ii[:6],'close']=11.
    b.loc[ii[6]:ii[11],'close']=10.
    import c102_lifecycle as frozen
    virtual=frozen.simulate(b,'S5-1')['position']
    actual=adapter().centre(b,'C102:S5-1')['position']
    expected=own.positions(b,'C102:S5-1')['position']
    assert virtual[idx[7]]>0
    assert not actual[b.vremya<own.START].any()
    assert actual[ii[7]]>0
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)
    assert not np.array_equal(np.where(b.vremya>=own.START,virtual,0.),actual)


def test_real_partial_money_kernel_matches_own_known_book():
    A=adapter()
    b=pd.DataFrame({'vremya':pd.to_datetime(['2015-01-02 11:00','2015-01-02 11:10','2015-01-02 11:20','2015-01-05 10:00','2015-01-05 10:10']),
        'open':[100.,100.,110.,133.1,146.41],'close':[100.,110.,121.,146.41,146.41],
        'div':[0.,0.,0.,.1,0.]})
    b['den']=b.vremya.dt.normalize();p=np.array([0.,1/3,2/3,1/3,0.])
    expected,trades=own.book(b,p,'T')
    actual=A.I.v_dni(b,p)
    pd.testing.assert_frame_equal(actual,expected.drop(columns='ticker'))
    actual_trades=A.trades({'bary':{'T':b}},{'T':p})
    assert len(actual_trades)==1
    assert actual_trades.rezultat.sum()==pytest.approx(trades.rezultat.sum())


def test_actual_same_bar_execution_mutation_is_caught(monkeypatch):
    original=adapter().centre
    def wrong(*a,**kw):
        answer=original(*a,**kw);answer['position']=np.roll(answer['position'],-1);return answer
    monkeypatch.setattr(adapter(),'centre',wrong)
    with pytest.raises(AssertionError):test_author_all18_against_independent_fresh_oracle('C102:S5-1')


def test_actual_postmask2014_mutation_is_caught(monkeypatch):
    import c102_lifecycle as frozen
    original=adapter().centre
    def wrong(b,rule,descriptor=None):
        answer=original(b,rule,descriptor)
        answer['position']=np.where(b.vremya>=own.START,frozen.simulate(b,rule.split(':')[1])['position'],0.)
        return answer
    monkeypatch.setattr(adapter(),'centre',wrong)
    with pytest.raises(AssertionError):test_author_fresh2015_not_postmasked_virtual_campaign()


def test_legacy_child_weighted_w5_preserves_netting_and_causalcut(monkeypatch):
    A=adapter()
    t=pd.to_datetime(['2014-12-18 11:00','2015-01-20 11:00','2015-01-20 11:10',
        '2015-01-20 11:20','2015-01-20 11:30','2015-01-20 11:40','2015-01-20 11:50'])
    b=pd.DataFrame({'vremya':t,'den':t.normalize(),'open':10.,'close':10.})
    first=np.array([1.,1.,0.,1.,1.,0.,0.]);second=np.array([0.,1.,0.,0.,0.,1.,0.])
    def engine(m,op):
        p=second if op.get('filtr_obem')==2. else first
        return {'T':p},A.trades(m,{'T':p}),None
    monkeypatch.setattr(A.E,'_odin',engine)
    monkeypatch.setattr(A.E,'_plecho',lambda *a:None)
    op={'strategiya':'S5','storony':'long','portfel':[{}, {'filtr_obem':2.}], 'razmer':1.}
    actual=A.control({'bary':{'T':b}},'S5',op)
    expected=own.control({'bary':{'T':b}},op)
    np.testing.assert_array_equal(actual['positions']['T'],[0.,0.,0.,.5,.5,.5,0.])
    np.testing.assert_array_equal(actual['positions']['T'],expected['positions']['T'])
    assert len(actual['sdelki'])==len(expected['sdelki'])==2
    assert actual['sdelki'].ves.tolist()==[.5,.5]
    assert actual['dni'].komissiya.sum()==pytest.approx(.0005)
    assert actual['sdelki'].rezultat.sum()==pytest.approx(-.001)
    assert actual['service']['child_minus_aggregate_net']==pytest.approx(-.0005)
    pd.testing.assert_frame_equal(actual['dni'],expected['dni'])
    changed,k=own.remove_best(actual['dni'],actual['sdelki'])
    assert k==1
    assert changed.net.sum()==pytest.approx(0.)


def test_actual_aggregate_series_w5_mutation_is_caught(monkeypatch):
    original=adapter().control
    def wrong(m,s,d):
        answer=original(m,s,d)
        answer['sdelki']=adapter().trades(m,answer['positions'])
        return answer
    monkeypatch.setattr(adapter(),'control',wrong)
    with pytest.raises(AssertionError):test_legacy_child_weighted_w5_preserves_netting_and_causalcut(monkeypatch)


@pytest.mark.parametrize('error',[ValueError,KeyboardInterrupt])
def test_own_durable_start_before_callback_and_terminal_error(tmp_path,error):
    import csv,json
    R=importlib.import_module('unit_replay_independent');cel=tmp_path/'cel';cel.mkdir()
    out=tmp_path/'out';out.mkdir()
    def fail(folder):
        rows=list(csv.DictReader((cel/'prosmotry_unit_replay_C100_102_S5.csv').open()))
        assert len(rows)==1 and 'START' in rows[0]['opisanie_ili_pravilo']
        raise error('known synthetic failure')
    with pytest.raises(error):R.evaluate('C100:S5-1',fail,out,cel,'synthetic-sha')
    records=json.loads((out/'outcomes.jsonl').read_text())
    assert records['status']==('INTERRUPTED' if error is KeyboardInterrupt else 'ERROR')


def test_own_existing_output_guard_precedes_market_io(tmp_path,monkeypatch):
    R=importlib.import_module('unit_replay_independent');inputs=importlib.import_module('unit_replay_io')
    sentinel=tmp_path/'sentinel';sentinel.write_text('preserved')
    def forbidden():raise AssertionError('market read')
    monkeypatch.setattr(inputs,'load_market',forbidden)
    monkeypatch.setattr(sys,'argv',['independent','--out',str(tmp_path),'--author','never-read.json'])
    with pytest.raises(FileExistsError):R.main()
    assert sentinel.read_text()=='preserved'


@pytest.mark.parametrize('error',[ValueError,KeyboardInterrupt])
def test_author_durable_start_and_error_before_any_result(tmp_path,error,monkeypatch):
    import csv,json
    IO=importlib.import_module('unit_replay_io');out=tmp_path/'out';out.mkdir()
    cel=tmp_path/'cel';cel.mkdir();sync=[];original=IO.os.fsync
    def synced(fd):sync.append(fd);return original(fd)
    monkeypatch.setattr(IO.os,'fsync',synced)
    def fail():
        rows=list(csv.DictReader((cel/'prosmotry_unit_replay_C100_102_S5.csv').open()))
        assert len(rows)==1 and 'START' in rows[0]['opisanie_ili_pravilo']
        assert sync
        assert json.loads((out/'outcomes.jsonl').read_text())['event']=='START'
        raise error('synthetic callback failure')
    with pytest.raises(error):IO.evaluate('C100:S5-1',fail,{},'S5',out,cel,out/'outcomes.jsonl','known-run','known-sha')
    records=[json.loads(line) for line in (out/'outcomes.jsonl').read_text().splitlines()]
    assert [r['event'] for r in records]==['START','INTERRUPTED' if error is KeyboardInterrupt else 'ERROR']
    assert records[0]['attempt_id']==records[1]['attempt_id']
    assert len(list(csv.DictReader((cel/'prosmotry_unit_replay_C100_102_S5.csv').open())))==1


def test_author_success_artifacts_preserved_after_later_error(tmp_path,monkeypatch):
    import hashlib,json
    IO=importlib.import_module('unit_replay_io');M=importlib.import_module('c100_reproduce')
    out=tmp_path/'out';out.mkdir();cel=tmp_path/'cel';cel.mkdir()
    monkeypatch.setattr(M,'metrics',lambda *a,**kw:{'sharpe_ew':1.})
    rez=dict(dni=pd.DataFrame({'net':[.1]}),sdelki=pd.DataFrame({'rezultat':[.1]}),
        events=pd.DataFrame({'poz':[0.]}),positions={'T':np.array([0.])})
    market={'bary':{'T':pd.DataFrame({'vremya':[pd.Timestamp('2015-01-02')],'close':[10.]})}}
    IO.evaluate('C100:S5-1',lambda:rez,market,'S5',out,cel,out/'outcomes.jsonl','run','sha')
    preserved={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'C100_S5-1').rglob('*') if p.is_file()}
    def fail():raise ValueError('later')
    with pytest.raises(ValueError):IO.evaluate('C100:S5-2',fail,{},'S5',out,cel,out/'outcomes.jsonl','run','sha')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in preserved.items())
    records=[json.loads(line) for line in (out/'outcomes.jsonl').read_text().splitlines()]
    assert [r['event'] for r in records]==['START','SUCCESS','START','ERROR']


def test_prepare_is_code_only_and_fixed18(tmp_path,monkeypatch):
    R=importlib.import_module('unit_replay_reproduce');IO=importlib.import_module('unit_replay_io')
    def forbidden():raise AssertionError('prepare attempted market read')
    monkeypatch.setattr(IO,'load_market',forbidden)
    contract=R.prepare()
    assert tuple(x['id'] for x in contract['centres'])==own.IDS
    assert contract['calls_per_complete_run']==20
    assert contract['view']=='NORMALIZED_REAL2015_STANDARD'


@pytest.mark.parametrize('kind',['missing_id','changed_size','changed_parameter','changed_sha'])
def test_actual_frozen_descriptor_mutations_rejected(kind):
    C=importlib.import_module('unit_replay_contract');contract=C.load()
    if kind=='missing_id':contract['centres'].pop()
    elif kind=='changed_size':contract['centres'][0]['size']=.5
    elif kind=='changed_parameter':contract['centres'][0]['parameter']=999
    else:contract['source_sha256'][next(iter(contract['source_sha256']))]='bad-sha'
    with pytest.raises(ValueError):C.validate(contract)


def test_author_existing_output_guard_before_market_read(tmp_path,monkeypatch):
    R=importlib.import_module('unit_replay_reproduce');IO=importlib.import_module('unit_replay_io')
    sentinel=tmp_path/'sentinel';sentinel.write_text('preserved')
    monkeypatch.setattr(R,'committed_descriptor',lambda:None)
    def forbidden():raise AssertionError('market read before output guard')
    monkeypatch.setattr(IO,'load_market',forbidden)
    with pytest.raises(FileExistsError):R.run(tmp_path,tmp_path/'cel')
    assert sentinel.read_text()=='preserved'


def test_shared_selected_loader_single_adjustment_and_no_future_io(tmp_path,monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    IO=importlib.import_module('unit_replay_io');D=importlib.import_module('c_dannye');IX=importlib.import_module('c_indeks')
    U=importlib.import_module('c103_units');calls=[]
    b=pd.DataFrame({'timestamp':pd.to_datetime(['2014-12-18 10:00','2015-01-20 10:00']),
        'open':[.007,.7],'high':[.008,.8],'low':[.006,.6],
        'close':[.007,.7],'volume':np.array([100,2],dtype='int64')})
    monkeypatch.setattr(D,'BUMAGI',['IRAO'])
    def read(path,columns,filters):
        calls.append(filters)
        assert ('timestamp','<',pd.Timestamp('2021-12-31')) in filters
        return pa.Table.from_pandas(b[columns],preserve_index=False)
    monkeypatch.setattr(pq,'read_table',read)
    monkeypatch.setattr(D,'chitat_imoex',lambda *a:pd.Series(dtype=float))
    monkeypatch.setattr(IX,'chitat',lambda *a:pd.Series(dtype=float))
    monkeypatch.setattr(D,'stavka',lambda *a:pd.Series([.1],index=[pd.Timestamp('2014-01-01')]))
    dividends=pd.DataFrame({'ticker':['IRAO'],'last_cum':[pd.Timestamp('2016-01-01')],'dps':[.1]})
    monkeypatch.setattr(IO,'load_dividends',lambda *a:dividends)
    def assembled(raw,*a,**kw):
        assert raw.open.iloc[1]==pytest.approx(.007)
        assert raw.volume.iloc[1]==200
        assert kw['dividendy'].dps.iloc[0]==pytest.approx(.001)
        return {'selected':raw}
    monkeypatch.setattr(D,'sobrat_rynok',assembled)
    market,source=IO.load_market()
    assert len(calls)==1 and 'normalized_standard_market' in source
    assert market['selected'].open.iloc[0]==.007


def test_actual_double_adjustment_mutation_is_caught(tmp_path,monkeypatch):
    U=importlib.import_module('c103_units');original=U.adjust_bars
    monkeypatch.setattr(U,'adjust_bars',lambda b,t,actions=None:original(original(b,t,actions),t,actions))
    with pytest.raises(AssertionError):test_shared_selected_loader_single_adjustment_and_no_future_io(tmp_path,monkeypatch)


def test_actual_missing_partial_fee_mutation_is_caught(monkeypatch):
    I=adapter().I;original=I.v_dni
    def wrong(*a,**kw):
        result=original(*a,**kw);result['net']+=result['komissiya'];result['komissiya']=0.
        return result
    monkeypatch.setattr(I,'v_dni',wrong)
    with pytest.raises(AssertionError):test_real_partial_money_kernel_matches_own_known_book()


@pytest.mark.parametrize('card',['C100','C101'])
def test_signal_mask_precedes_execute_while_fresh2015_event_still_fills(card,monkeypatch):
    module=importlib.import_module('c100_signals' if card=='C100' else 'c101_signals')
    t=pd.to_datetime(['2014-12-18 11:00','2014-12-18 11:10','2015-01-20 10:00',
        '2015-01-20 10:30','2015-01-20 11:00','2015-01-20 11:10','2015-01-21 10:30'])
    b=pd.DataFrame({'vremya':t});raw=np.array([True,False,False,False,True,False,False])
    monkeypatch.setattr(module,'signals',lambda *a,**kw:raw.copy())
    actual=adapter().centre(b,card+':S5-1')['position']
    np.testing.assert_array_equal(actual,[0,0,0,0,0,1,0])
    wrong=np.where(t>=own.START,module.execute(b,raw,'S5'),0.)
    assert wrong[2]==1 and actual[2]==0


@pytest.mark.parametrize('rule',['C100:S5-1','C102:S5-1'])
def test_synthetic_artifact_comparison_exercises_independent_runner(tmp_path,monkeypatch,rule):
    R=importlib.import_module('unit_replay_independent');IO=importlib.import_module('unit_replay_io')
    round_,name=rule.split(':');b,idx=previous_fixture(int(round_[1:]),name)
    b=shift_target_to_2015(b,idx);b['den']=b.vremya.dt.normalize()
    b['i_setki']=np.arange(len(b))
    market=dict(bary={'T':b},bumagi=['T'],setka=pd.DatetimeIndex(b.vremya),
        stavka=pd.Series(.05,index=pd.date_range('2014-01-01','2021-12-30')))
    monkeypatch.setattr(adapter().E,'_plecho',lambda *a:None)
    ownout=tmp_path/'own';ownout.mkdir()
    independent=R.centre(market,rule,ownout);independent['_artifact_folder']=str(ownout)
    authorout=tmp_path/'author';authorout.mkdir();cel=tmp_path/'cel';cel.mkdir()
    module=importlib.import_module(adapter().MODULES[round_])
    descriptor=dict(id=rule,parameter=module.CENTRES[name])
    actual=IO.evaluate(rule,lambda:adapter().central(market,descriptor),market,'S5',
        authorout,cel,authorout/'outcomes.jsonl','synthetic','sha')
    ownresult=dict(controls={},centres={rule:independent})
    authorresult=dict(controls={},centres={rule:actual},evaluations={rule:rule.replace(':','_')})
    assert R.compare(ownresult,authorresult,authorout)<1e-10
    # Real artifact corruption must be caught rather than ignored.
    path=authorout/rule.replace(':','_')/'events.parquet'
    broken=pd.read_parquet(path);broken.loc[0,'poz']=.25;broken.to_parquet(path,index=False)
    with pytest.raises(AssertionError):R.compare(ownresult,authorresult,authorout)


def test_independent_main_accounts_exactly20_mocked_calls(tmp_path,monkeypatch):
    import csv,json
    R=importlib.import_module('unit_replay_independent');IO=importlib.import_module('unit_replay_io')
    C=importlib.import_module('unit_replay_contract');A=importlib.import_module('unit_replay_reproduce')
    b=pd.DataFrame({'vremya':[pd.Timestamp('2015-01-02')],'close':[10.]})
    monkeypatch.setattr(IO,'load_market',lambda:({'bary':{'T':b}},{}))
    monkeypatch.setattr(C,'load',lambda:{'controls':{'S5':{},'S6':{}},'goal_csv':{'synthetic':True}})
    monkeypatch.setattr(A,'committed_descriptor',lambda:None)
    monkeypatch.setattr(R,'centre',lambda *a:{'synthetic':True})
    monkeypatch.setattr(R,'control',lambda *a:{'synthetic':True})
    def checked(own_result,author,root):
        assert set(own_result['centres'])==set(own.IDS)
        assert set(own_result['controls'])=={'S5','S6'}
        return 0.
    monkeypatch.setattr(R,'compare',checked)
    cel=tmp_path/'cel';cel.mkdir();monkeypatch.setattr(R,'CEL',cel)
    author=tmp_path/'author.json';author.write_text('{}')
    (tmp_path/'inputs.json').write_text(json.dumps({'selected_inputs_sha256':{}}))
    out=tmp_path/'new'
    monkeypatch.setattr(sys,'argv',['independent','--out',str(out),'--author',str(author)])
    R.main()
    outcomes=[json.loads(line) for line in (out/'outcomes.jsonl').read_text().splitlines()]
    assert len(outcomes)==len(set(x['attempt_id'] for x in outcomes))==20
    assert all(x['status']=='SUCCESS' for x in outcomes)
    for strategy in ('S5','S6'):
        rows=list(csv.DictReader((cel/f'prosmotry_unit_replay_C100_102_{strategy}.csv').open()))
        assert len(rows)==10


def test_changed_control_descriptor_rejected_before_history():
    C=importlib.import_module('unit_replay_contract');contract=C.load()
    contract['controls']['S5']['filtr_obem']=999.
    with pytest.raises(ValueError):C.validate(contract)


def test_changed_goal_values_rejected_before_history():
    C=importlib.import_module('unit_replay_contract');contract=C.load()
    contract['goal_csv']['values']['S5']['sharpe_ew']+=.01
    with pytest.raises(ValueError):C.validate(contract)
