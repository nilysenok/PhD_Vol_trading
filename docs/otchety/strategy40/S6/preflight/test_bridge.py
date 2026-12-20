"""Small fixture checks only. No actual market paths or output inspection."""
import json
from pathlib import Path
import tempfile
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from envelope import TEMP, DAYS, WEEK, RAW, STD, W, RW, ROLES, limit, inventory, sha
from r_inputs import (START, STOP, REF, selected, bars_panel, validate_clock,
                      validate_frame, recover_inputs, select_manifest, assemble)
from fixture import panel, aux_values
from c110_independent_fixtures import nominal
from publication import WaveBudget, Session, accounting, ALL, saved
from rupture import forecast


def test_limits():
    assert (DAYS,WEEK,RAW,STD)==(2921,2087,7150608,1915866)
    assert W==17*2087
    assert limit('CTRL','original_unmasked_standard','trades')==22*W
    assert limit('CTRL','normalized_cut_fullraw','ledger')==44*RW+68
    assert limit('REF118','primary','day_hours')==0
    assert limit('DAY','primary','evening')==0
    assert limit('BASE','primary','events')==2*W
    assert limit('T','primary','orders')==RW
    for role,plan in zip(ROLES,forecast(HERE/'limit02.jsonl')):
        assert plan['role']==role and len(inventory(role))==232
        assert plan['rows']==sum(limit(*tag) for tag,_ in inventory(role))
        assert plan['reserved']<=2**30<plan['without_clone']
    with pytest.raises(ValueError):
        forecast(HERE/'limit01.jsonl')


def test_projection():
    doc = dict(attempt_id='id',name=REF,run_id='run',provenance_sha256='sha',strategy='S6',
               views=dict(primary=dict(metrics={'private':'unneeded, ] } " | {'},
                    metadata={'rate_evidence_schema':{'rate_base_nominal':{'index_name':None}},
                              'rate_view_proof':{},'rate_view_id':'v','secret':[1,2]},
                    artifacts=dict(positions={'ignored':True},c105_rate_base_nominal={'path':'allowed'}))))
    raw = json.dumps(doc).encode()
    projection = select_manifest(raw)
    assert set(projection['views']['primary'])=={'metadata','artifacts'}
    assert projection['views']['primary']['artifacts']=={'c105_rate_base_nominal':{'path':'allowed'}}
    assert 'secret' not in projection['views']['primary']['metadata']
    with pytest.raises(ValueError):
        select_manifest(b'{"name":"injected",'+raw[1:])


@pytest.mark.parametrize('bad',[[],['2021-12-31'],['2014-01-02','2014-01-01'],
    ['2014-01-01','2014-01-01'],['2013-12-31'],['2014-01-01 10:00+03:00']])
def test_clock(bad):
    with pytest.raises(ValueError):
        validate_clock(pd.DatetimeIndex(bad),'test',lower=START)


def test_controlled_assembly():
    raw = panel('positive')
    aux = aux_values(raw)
    full,std,old,s = assemble(raw,aux,nominal())
    assert len(full['bary']['SBER'])==len(std['bary']['SBER'])+2
    assert len(full['bary'])==17
    assert s['normalized_dividends'].dps.tolist()==[.4,.4,.15]
    assert s['rate_base_calendar'].loc['2014-04-25']==.075
    assert s['rate_adjusted_calendar'].loc['2014-04-25']==.07
    assert s['rate_adjusted_calendar'].loc['2014-04-28']==.075
    for key in ('open','volume'):
        a,b = old['bary']['IRAO'][key],std['bary']['IRAO'][key]
        assert a.iat[0]==b.iat[0]
        assert b.iat[-1]==(a.iat[-1]/100 if key=='open' else a.iat[-1]*100)
    full['bary']['SBER'].loc[0,'i_setki'] = -1
    with pytest.raises(ValueError,match='ticker index'):
        validate_frame(full,'full')
    aux['dividends'].loc[1,'last_cum'] = STOP
    with pytest.raises(ValueError,match='dividends'):
        assemble(raw,aux,nominal())


def test_no_source_read_on_denial(tmp_path):
    with pytest.raises(ValueError,match='generated only'):
        recover_inputs(tmp_path,'author')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('cause',[KeyboardInterrupt,ValueError])
def test_real_start_and_stop(cause):
    TEMP.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)/'author'
        root.mkdir()
        b = WaveBudget(root,'author',HERE/'limit02.jsonl')
        session = Session(b,dict(kind='cash',role='author',synthetic=True))
        session.record_inputs(dict(run_id=session.uid,role='author'))
        path = root/'selected/lifecycle.jsonl'
        def fail():
            assert (root/'attempts.csv').read_bytes()==accounting(session.starts,'cash')
            assert json.loads(path.read_bytes().splitlines()[-1])==session.starts[0]
            assert session.starts[0]['name']==ALL[0]
            raise cause('simulated outage')
        with pytest.raises(cause):
            try:
                session.attempt(ALL[0],fail,None)
            except BaseException as e:
                session.aborted(e)
                raise
        target = 'INTERRUPTED' if cause is KeyboardInterrupt else 'ERROR'
        events = list(map(json.loads,path.read_bytes().splitlines()))
        assert [x['status'] for x in events]==['RUN_START','START',target,'RUN_'+target]
        assert events[-1]['not_run']==list(ALL[1:])
        assert list(map(json.loads,session.boot.read_bytes().splitlines()))[-1]['status']==target
        with pytest.raises(ValueError):
            session.attempt(ALL[0],fail,None)
        with pytest.raises(ValueError):
            saved(root,'author','cash')


def test_decision_fields():
    from admission import decision, request
    right = request('author','01','a'*64)
    def read(raw):
        return decision(raw,'author','01','a'*64)
    assert read(json.dumps(right))==right
    for extra in [dict(calls=8.),dict(role='independent'),dict(proof_sha256='0'*64),
                  dict(out='../tmp'),dict(extra=True),dict(attempt='02'),dict(cutoff='2021-12-31')]:
        with pytest.raises(ValueError):
            read(json.dumps(dict(right,**extra)))
    with pytest.raises(ValueError):
        read('{"calls":8,'+json.dumps(right)[1:])


def test_denied_before_boot(monkeypatch,tmp_path):
    import admission
    monkeypatch.setattr(admission,'COORD',tmp_path)
    monkeypatch.setattr(admission,'history_inputs',lambda r:pytest.fail('early ETL'))
    monkeypatch.setattr(admission,'Session',lambda *a:pytest.fail('early BOOT'))
    with pytest.raises(FileNotFoundError):
        admission.run('author','01',HERE/'check01.jsonl')
    assert not list(tmp_path.iterdir())


def test_signed_aux_and_edge(tmp_path):
    from fixture import place
    from r_inputs import read_prices
    TEMP.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP) as root:
        base = Path(root)/'generated'
        raw,aux = place(base,'cash')
        paths = [base/'1734'/k for k in ('inputs.json','selected/manifest.json')]
        pins = [sha(p.read_bytes()) for p in paths]
        assert selected(base/'1734',pins)['index_days'].equals(aux['index_days'])
        for p in paths:
            p.write_bytes(p.read_bytes()+b' ')
        with pytest.raises(ValueError,match='SHA'):
            selected(base/'1734',pins)
        dest = base/'M10/AFLT.parquet'
        frame = pd.read_parquet(dest)
        assert read_prices(dest).vremya.min()>=START
        frame.iloc[-1,0] = STOP-pd.Timedelta(minutes=1)
        frame.to_parquet(dest,index=False)
        with pytest.raises(ValueError,match='overlap'):
            bars_panel(base/'M10')


def test_witness(tmp_path):
    from c104_artifacts import save_table
    from witness import encode
    p = tmp_path/'old/primary/orders.parquet'
    p.parent.mkdir(parents=True)
    f = pd.DataFrame(dict(ticker=['A','B'],bar=[0,5]))
    rc = save_table(f,p,tmp_path)
    assert encode(f,rc,'orders','old')==p.read_bytes()
    for change in (f.iloc[::-1].reset_index(drop=True),f.astype({'bar':float}),f.iloc[:0],
                   f[['bar','ticker']],f.assign(bar=[0,6]),f.set_index('ticker',drop=False)):
        with pytest.raises(ValueError):
            encode(change,rc,'orders','old')
    for field in (dict(path='../../x'),dict(rows=2.),dict(sha256='a'*64)):
        with pytest.raises(ValueError):
            encode(f,dict(rc,**field),'orders','old')


@pytest.mark.parametrize('name',['orders','ledger','events','decisions','crossings'])
def test_empty_schema(name,tmp_path):
    from witness import encode
    from c104_artifacts import save_table
    p = tmp_path/('old/primary/'+name+'.parquet')
    p.parent.mkdir(parents=True)
    f = pd.DataFrame(columns=['ticker','bar'])
    if name=='decisions':
        f['selected'] = pd.Series(dtype=bool)
    rc = save_table(f,p,tmp_path)
    typed = f.astype({'bar':'int64'})
    assert encode(typed,rc,name,'old')==p.read_bytes()
    with pytest.raises(ValueError):
        encode(typed,dict(rc,dtypes=list(map(str,typed.dtypes))),name,'old')
    with pytest.raises(ValueError,match='past dtypes'):
        encode(typed,dict(rc,path='old/primary/dni.parquet'),'dni','old')


def test_missing_repeated_step(tmp_path):
    from c104_artifacts import save_table
    from fixture import reference_steps
    from step_projection import restore, nominal_table
    from c_dannye import _v_kalendar
    expected = reference_steps()
    calendar = _v_kalendar(expected,START,STOP-pd.Timedelta(days=1))
    steps = restore(calendar)
    assert steps.equals(expected) and steps.loc['2017-12-18']==calendar.loc['2017-12-17']
    schema = dict(name=expected.name,index_name=expected.index.name)
    more = expected.copy()
    more.loc[pd.Timestamp('2018-03-01')] = .10
    more = more.sort_index()
    assert _v_kalendar(more,START,calendar.index[-1]).equals(calendar)
    for folder,s in (('real',expected),('lost',more)):
        p = tmp_path/folder/'primary/c105_rate_base_nominal.parquet'
        p.parent.mkdir(parents=True)
        record = save_table(pd.DataFrame(dict(date=s.index,nominal_rate=s.to_numpy())),p,tmp_path)
        if folder=='lost':
            with pytest.raises(ValueError,match='past table shape'):
                nominal_table(calendar,record,schema,folder)
        else:
            pd.testing.assert_series_equal(nominal_table(calendar,record,schema,folder),expected)
            changed = calendar.copy()
            changed.loc['2015-01-01':] = .11
            with pytest.raises(ValueError,match='SHA'):
                nominal_table(changed,record,schema,folder)
    for bad in (calendar.iloc[1:],calendar.iloc[:-1],calendar.iloc[::-1],
                calendar.rename('other'),calendar.astype('float32'),calendar.drop(calendar.index[202])):
        with pytest.raises(ValueError):
            restore(bad)


def test_all_times():
    from witness import time_hashes
    from envelope import SYMBOLS
    ts = pd.date_range('2015-01-02 10:00',periods=2,freq='10min')
    frames = {s:dict(rows=2,time_sha256=sha(ts.asi8.astype('<i8').tobytes())) for s in SYMBOLS}
    book = pd.concat([pd.DataFrame(dict(ticker=s,bar=[0,1],vremya=ts,position=0.)) for s in SYMBOLS],
                     ignore_index=True)
    time_hashes(book,frames)
    book.loc[7,'vremya'] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError,match='time inventory'):
        time_hashes(book,frames)


def test_rate_physical_selection():
    from step_projection import bounded_rate
    from r_inputs import selected_schema
    from fixture import reference_steps
    from c_dannye import _v_kalendar
    s = reference_steps()
    s.loc[START-pd.Timedelta(days=1)] = .055
    day = _v_kalendar(s,START-pd.Timedelta(days=1),STOP-pd.Timedelta(days=1))
    wire = day.to_frame('__series_value__').to_parquet(index=True,row_group_size=317)
    assert bounded_rate(wire,selected_schema(day)).equals(day.loc[START:])
    with pytest.raises(ValueError):
        bounded_rate(wire,dict(selected_schema(day),shape=[1]))
    day.loc[STOP] = .10
    with pytest.raises(ValueError,match='1734 rate bound'):
        bounded_rate(day.to_frame('__series_value__').to_parquet(index=True),selected_schema(day))
