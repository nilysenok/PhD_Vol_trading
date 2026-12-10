"""Known C102 stateful lifecycle tests. No real data/network."""
import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c102_independent as own
from c99x_independent import book


def author():return importlib.import_module('c102_lifecycle')


def fixture(name):
    rows=[]
    dates=pd.bdate_range('2020-01-02',periods=32)
    for day in dates:
        for j in range(12):rows.append((day+pd.Timedelta(hours=10,minutes=10*j),10.,11.,9.,10.,10.))
    b=pd.DataFrame(rows,columns=['vremya','open','high','low','close','volume']);idx=np.arange(24*12,25*12)
    if name=='S5-1':
        b.loc[idx[:6],['high','close']]=[12.,11.]
        b.loc[idx[6],'close']=10.
        b.loc[idx[7]:idx[8],['low','close']]=[6.,7.]
        b.loc[idx[9]:idx[11],['high','close']]=[13.,12.]
    else:
        b.loc[idx[6],['high','close']]=[13.,12.]
        if name.startswith('S6'):b.loc[idx[:6],['high','low','close']]=10.
        if name=='S5-2':
            b.loc[idx[6],'volume']=1000.;b.loc[idx[7],'volume']=80.;b.loc[idx[8],'volume']=50.
        if name=='S5-3':
            b.loc[idx[7]:idx[8],'close']=10.
        if name=='S6-1':
            b.loc[idx[7],'volume']=30.;b.loc[idx[8],'volume']=60.;b.loc[idx[9],'volume']=30.
        if name=='S6-2':
            b.loc[idx[6],['high','low','close']]=12.
            b.loc[idx[7],['high','low','close','volume']]=[5.,5.,5.,100.]
        if name=='S6-3':
            b.loc[idx[7],['high','low','close','volume']]=[12.,12.,12.,100.]
            b.loc[idx[8],['high','low','close','volume']]=[10.,10.,10.,100.]
    return b,idx


EXPECTED={'S5-1':[0,1/3,2/3,1,2/3,1/3,0],
          'S5-2':[0,1,1,0,0,0,0], 'S5-3':[0,1,1,0,0,0,0],
          'S6-1':[0,1,.75,.25,0,0,0], 'S6-2':[0,1,0,0,0,0,0], 'S6-3':[0,1,1,0,0,0,0]}


@pytest.mark.parametrize('name',list(EXPECTED))
def test_six_known_lifecycles(name):
    b,idx=fixture(name);a=author().simulate(b,name)['position'];expected=own.simulate(b,name)['position']
    np.testing.assert_allclose(expected[idx[6]:idx[6]+7],EXPECTED[name],atol=1e-12)
    np.testing.assert_allclose(a,expected,atol=1e-12,rtol=0)
    assert np.all((a>=0)&(a<=1))


@pytest.mark.parametrize('name',list(EXPECTED))
def test_future_corruption_keeps_prior_positions_and_caps(name):
    b,idx=fixture(name);a=author().simulate(b,name)
    damaged=b.copy();cut=idx[9]
    damaged.loc[cut:,['open','high','low','close']]*=5.;damaged.loc[cut:,'volume']*=7.
    z=author().simulate(damaged,name)
    np.testing.assert_array_equal(a['position'][:cut],z['position'][:cut])


def test_grid_one_step_per_gap_and_fee_each_change():
    b,idx=fixture('S5-1');r=author().simulate(b,'S5-1');p=r['position']
    np.testing.assert_allclose(p[idx[7]:idx[10]],[1/3,2/3,1])
    expected=.0005*np.abs(np.diff(np.r_[0.,p])).sum()
    assert r['ledger'].fee.sum()==pytest.approx(expected)
    b['den']=b.vremya.dt.normalize()
    assert book(b,p,.0005).komissiya.sum()==pytest.approx(expected)


def test_dividend_forbids_growth_but_not_sales():
    b,idx=fixture('S5-1');b['zapret_div']=False;b.loc[idx[8],'zapret_div']=True
    p=author().simulate(b,'S5-1')['position']
    assert p[idx[7]]==pytest.approx(1/3)
    assert p[idx[8]]==pytest.approx(1/3)
    assert p[idx[9]]==pytest.approx(2/3)


def test_zero_volume_skips_automaton_but_pending_exit_executes():
    b,idx=fixture('S5-3');b.loc[idx[8],'volume']=0
    p=author().simulate(b,'S5-3')['position']
    assert p[idx[9]]==1 #one deficit only; zero-v secondbar cannot add
    b,idx=fixture('S5-2');b.loc[idx[9],'volume']=0
    assert author().simulate(b,'S5-2')['position'][idx[9]]==0


def test_volume_generations_do_not_reuse_overshoot():
    b,idx=fixture('S6-3');p=author().simulate(b,'S6-3')['position']
    assert p[idx[8]]==1 #huge entry bar closed only first block
    assert p[idx[9]]==0 #second distinct lower block closes


def test_budget_does_not_recover_after_rebound():
    b,idx=fixture('S5-3')
    b.loc[idx[7],'close']=10.;b.loc[idx[8],'close']=12.;b.loc[idx[9],'close']=10.
    p=author().simulate(b,'S5-3')['position']
    assert p[idx[9]]==1 and p[idx[10]]==0


def cap_fixture():
    b,idx=fixture('S5-2');b.loc[idx[7]:,'volume']=0.;b.loc[idx[7],'volume']=1.
    cap=b.vremya.iloc[idx[7]].normalize()+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
    return b,idx,cap


def test_calendar_cap_uses_weekdays_not_observed_sessions():
    b,idx,cap=cap_fixture()
    without_cap_day=b[b.vremya.dt.normalize()!=cap.normalize()].reset_index(drop=True)
    r=author().simulate(without_cap_day,'S5-2');t=pd.DatetimeIndex(without_cap_day.vremya)
    first=np.flatnonzero(t>=cap)[0]
    assert r['position'][first-1]==1 and r['position'][first]==0
    assert pd.Timestamp(r['campaigns'][0]['cap'])==cap
    assert r['ledger'].iloc[-1].reason=='cap' and r['ledger'].iloc[-1].signal_bar==-1


def test_missing_cap_1000_fills_first_existing_zero_volume_bar():
    b,idx,cap=cap_fixture();b=b[b.vremya!=cap].reset_index(drop=True)
    r=author().simulate(b,'S5-2');t=pd.DatetimeIndex(b.vremya);first=np.flatnonzero(t>=cap)[0]
    assert b.volume.iloc[first]==0
    assert r['position'][first-1]==1 and r['position'][first]==0
    assert r['ledger'].iloc[-1].timestamp==b.vremya.iloc[first]


def test_cap_overrides_pending_grid_purchase():
    b,idx=fixture('S5-1');b.loc[idx[7]:,'close']=10.
    cap=b.vremya.iloc[idx[7]].normalize()+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
    i=np.flatnonzero(pd.DatetimeIndex(b.vremya)>=cap)[0]
    b.loc[i-1,'close']=7.;b.loc[i,'volume']=0.
    r=author().simulate(b,'S5-1')
    assert r['position'][i-1]==pytest.approx(1/3)
    assert r['position'][i]==0 and r['ledger'].iloc[-1].reason=='cap'


def test_cap_date_is_independent_of_future_prices_and_volume():
    b,idx,cap=cap_fixture();a=author().simulate(b,'S5-2')
    changed=b.copy();changed.loc[idx[8]:,['open','high','low','close']]*=20
    changed.loc[idx[8]:,'volume']=100000
    z=author().simulate(changed,'S5-2')
    assert a['campaigns'][0]['cap']==z['campaigns'][0]['cap']==cap


def test_frozen_volume_campaign_survives_new_nan_parameters(monkeypatch):
    b,idx,cap=cap_fixture();expected=author().simulate(b,'S5-2')['position']
    original=author().context
    def broken_future_inputs(x):
        bb,d=original(x);d.loc[d.index>b.vremya.iloc[idx[7]].normalize(),['atr20','vol20']]=np.nan
        return bb,d
    monkeypatch.setattr(author(),'context',broken_future_inputs)
    np.testing.assert_array_equal(author().simulate(b,'S5-2')['position'],expected)


@pytest.mark.parametrize('name',list(EXPECTED))
def test_oracle_catches_same_bar_execution_mutation(monkeypatch,name):
    original=author().simulate
    def wrong(*a,**kw):
        r=original(*a,**kw);r['position']=np.roll(r['position'],-1);return r
    monkeypatch.setattr(author(),'simulate',wrong)
    with pytest.raises(AssertionError):test_six_known_lifecycles(name)


def test_fee_oracle_catches_partial_changes_omitted(monkeypatch):
    original=author().simulate
    def wrong(*a,**kw):
        r=original(*a,**kw);r['ledger'].loc[r['ledger'].old_x.gt(0)&r['ledger'].x.gt(0),'fee']=0.
        return r
    monkeypatch.setattr(author(),'simulate',wrong)
    with pytest.raises(AssertionError):test_grid_one_step_per_gap_and_fee_each_change()


def test_calendar_oracle_catches_observed_session_cap_mutation(monkeypatch):
    # A missing entire cap day must not postpone it to the seventh weekday.
    actual=author().calendar_cap
    monkeypatch.setattr(author(),'calendar_cap',lambda x:actual(x)+pd.offsets.BDay(1))
    with pytest.raises(AssertionError):test_calendar_cap_uses_weekdays_not_observed_sessions()


def test_fifo_uses_campaign_reference_price_and_actual_fill_fees():
    runner=importlib.import_module('c102_reproduce')
    b=pd.DataFrame({'open':[10.,12.,11.],'close':[10.,12.,11.]})
    ledger=pd.DataFrame({'bar':[0,1,2],'delta_x':[.5,.5,-1.],
                        'campaign':[1,1,1],'fee':[.00025,.00025,.0005]})
    result=runner.diagnostic(b,{'ledger':ledger,'campaigns':[{'campaign':1,'entry_bar':0}]})
    assert result['K']==1
    assert result['fifo_realized']==pytest.approx(-.0011)
    assert result['cash_fees']==pytest.approx(.0011)
    assert result['contract_fees']==pytest.approx(.001)
    assert result['fifo_unrealized']==0


def test_fractional_dividend_and_full_delta_commission_in_main_book():
    b=pd.DataFrame({'den':pd.to_datetime(['2020-01-02','2020-01-02','2020-01-03']),
                    'open':[10.,10.,10.],'close':[10.,10.,10.],'div':[0.,0.,.1]})
    result=book(b,np.array([0.,.5,0.]),.0005)
    assert result.net.sum()==pytest.approx(.5*.87*.1-.0005)


def test_inventory_calendar_cap_wins_over_pending_partial_sale():
    b,idx=fixture('S5-1');b.loc[idx[7]:,'close']=10.
    cap=b.vremya.iloc[idx[7]].normalize()+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
    i=np.flatnonzero(pd.DatetimeIndex(b.vremya)>=cap)[0]
    # Build two-thirds inventory early, then hold at10 (no grid boundary).
    b.loc[idx[7],'close']=9.;b.loc[i-1,'close']=12.
    p=author().simulate(b,'S5-1')['position']
    assert p[i-1]==pytest.approx(2/3)
    assert p[i]==0


def test_real_financial_kernel_fractional_series_gap_dividend_and_fees():
    import c_ispolnenie as I
    b=pd.DataFrame({'vremya':pd.to_datetime(['2020-01-02 11:00','2020-01-02 11:10','2020-01-02 11:20','2020-01-03 10:00','2020-01-03 10:10']),
                    'open':[100.,100.,110.,133.1,146.41],
                    'close':[100.,110.,121.,146.41,146.41], 'div':[0.,0.,0.,.1,0.]})
    b['den']=b.vremya.dt.normalize();p=np.array([0.,1/3,2/3,1/3,0.])
    expected=2*np.log(1.1)+(2/3)*.87*.1-.0005*(4/3)
    actual=I.v_dni(b,p)
    assert actual.net.sum()==pytest.approx(expected)
    assert actual.oborot.sum()==pytest.approx(4/3)
    assert actual.komissiya.sum()==pytest.approx(.0005*4/3)
    pd.testing.assert_frame_equal(actual.set_index('den').sort_index(),book(b,p,.0005).set_index('den').sort_index(),check_like=True)
    trades=I.sdelki_iz_pozicij({'T':b},{'T':p},{'T':np.zeros(len(b),np.int8)})
    assert len(trades)==1
    assert trades.rezultat.sum()==pytest.approx(expected)


def test_right_boundary_keeps_unexecuted_close_marked_to_market():
    b,idx=fixture('S5-2');b=b.iloc[:idx[8]+1]
    # Exit signal is on last closed bar, no synthetic future fill.
    assert author().simulate(b,'S5-2')['position'][-1]==1


def test_frozen_atr_is_not_replaced_next_day(monkeypatch):
    b,idx=fixture('S5-3');b.loc[idx[7]:,'close']=12.
    b.loc[idx[7],'close']=10.4
    j=idx[0]+12;b.loc[j,'close']=9.6
    baseline=author().simulate(b,'S5-3')['position']
    assert baseline[j]==1 and baseline[j+1]==0
    original=author().context
    def new_daily_atr(x):
        bb,d=original(x);d.loc[d.index>b.vremya.iloc[idx[7]].normalize(),'atr20']=100.
        return bb,d
    monkeypatch.setattr(author(),'context',new_daily_atr)
    np.testing.assert_array_equal(author().simulate(b,'S5-3')['position'],baseline)


def test_oracle_catches_frozen_atr_replaced_mutation(monkeypatch):
    original=author().next_target
    def wrong(name,r,s,x,c,p,v):
        if name=='S5-3':s['a']=100.
        return original(name,r,s,x,c,p,v)
    monkeypatch.setattr(author(),'next_target',wrong)
    with pytest.raises(AssertionError):test_six_known_lifecycles('S5-3')


def test_oracle_catches_current_day_atr_mutation(monkeypatch):
    original=author().context
    def wrong(x):
        bb,d=original(x);prev=d.close.shift()
        tr=pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
        d['atr20']=tr.rolling(20,min_periods=20).mean() #wrong current-day TR
        return bb,d
    monkeypatch.setattr(author(),'context',wrong)
    with pytest.raises(AssertionError):test_six_known_lifecycles('S5-3')


def test_oracle_catches_future_day_volume_mutation(monkeypatch):
    original=author().context
    def wrong(x):
        bb,d=original(x);d['vol20']=d.volume #wrong entire current-day volume
        return bb,d
    monkeypatch.setattr(author(),'context',wrong)
    with pytest.raises(AssertionError):test_six_known_lifecycles('S5-2')


@pytest.mark.parametrize('error',[ValueError,KeyboardInterrupt])
def test_durable_start_precedes_failing_callback(tmp_path,error,monkeypatch):
    import csv,json
    runner=importlib.import_module('c102_reproduce');cel=tmp_path/'cel';cel.mkdir()
    outcomes=tmp_path/'outcomes.jsonl'
    synced=[];original_fsync=runner.os.fsync
    def sync(fd):synced.append(fd);return original_fsync(fd)
    monkeypatch.setattr(runner.os,'fsync',sync)
    def fail():
        rows=list(csv.DictReader((cel/'prosmotry_c102_S5.csv').open()))
        assert len(rows)==1 and 'START' in rows[0]['opisanie_ili_pravilo']
        assert 'run_id=test-run' in rows[0]['opisanie_ili_pravilo']
        assert synced #START was flushed and fsynced before callback
        raise error('synthetic failure')
    with pytest.raises(error):
        runner.evaluate('S5-1',fail,{},'S5',cel=cel,outcomes=outcomes,
                        manifests=tmp_path/'manifests',data=tmp_path/'data',
                        provenance_sha='known-provenance',run_id='test-run')
    records=[json.loads(x) for x in outcomes.read_text().splitlines()]
    assert len(records)==1
    assert records[0]['status']==('INTERRUPTED' if error is KeyboardInterrupt else 'ERROR')
    assert records[0]['provenance_sha256']=='known-provenance'
    assert len(synced)>=2 #START plus durable outcome
    assert len(list(csv.DictReader((cel/'prosmotry_c102_S5.csv').open())))==1


def test_durable_previous_success_survives_later_failure(tmp_path,monkeypatch):
    import csv,json,hashlib
    runner=importlib.import_module('c102_reproduce');cel=tmp_path/'cel';cel.mkdir()
    paths=dict(cel=cel,outcomes=tmp_path/'outcomes',manifests=tmp_path/'manifests',data=tmp_path/'data')
    monkeypatch.setattr(runner,'metrics',lambda *a,**k:{'sharpe_ew':1.})
    rez={'dni':pd.DataFrame({'net':[.1]}),'sdelki':pd.DataFrame({'rezultat':[.1]}),'ledger':pd.DataFrame({'fee':[.0005]})}
    runner.evaluate('S5-1',lambda:rez,{},'S5',**paths)
    preserved={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths['data'].rglob('*') if p.is_file()}
    def fail():raise ValueError('later')
    with pytest.raises(ValueError):runner.evaluate('S5-2',fail,{},'S5',**paths)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in preserved.items())
    rows=[json.loads(x) for x in paths['outcomes'].read_text().splitlines()]
    assert [r['status'] for r in rows]==['SUCCESS','ERROR']
    assert len(list(csv.DictReader((cel/'prosmotry_c102_S5.csv').open())))==2
    assert len(list(paths['manifests'].glob('*.json')))==1


def test_check_mode_does_not_create_attempt_records(tmp_path):
    runner=importlib.import_module('c102_reproduce')
    def fail():raise ValueError('check only')
    with pytest.raises(ValueError):
        runner.evaluate('S5-1',fail,{},'S5',check=True,cel=tmp_path/'cel',
                        outcomes=tmp_path/'outcome',data=tmp_path/'data',manifests=tmp_path/'manifest')
    assert not list(tmp_path.iterdir())


def test_selected_development_digest_ignores_synthetic_future_rows():
    provenance=importlib.import_module('c102_provenance')
    fake=pd.DataFrame({'vremya':pd.to_datetime(['2021-12-30','2030-01-01']), 'close':[10.,100.]})
    def selected(x):return {'bary':{'T':x.loc[x.vremya<pd.Timestamp('2021-12-31')].copy()}}
    first=provenance.fingerprints(selected(fake))
    fake.loc[1,'close']=-123456.
    assert provenance.fingerprints(selected(fake))['selected_market_sha256']==first['selected_market_sha256']
    fake.loc[0,'close']=11.
    assert provenance.fingerprints(selected(fake))['selected_market_sha256']!=first['selected_market_sha256']
    keys=first['code_sha256']
    assert any(k.endswith('c_ispolnenie.py') for k in keys)
    assert any(k.endswith('c_pokazateli.py') for k in keys)
    assert any(k.endswith('c_stress.py') for k in keys)
    assert all(not k.endswith(('.parquet','.csv')) for k in keys)


def test_digest_covers_schema_index_and_values():
    digest=importlib.import_module('c102_provenance').digest
    f=pd.DataFrame({'a':[1.,2.]})
    assert digest(f)!=digest(f.astype('float32'))
    moved=f.copy();moved.index=[10,20]
    assert digest(f)!=digest(moved)
    assert digest(f)!=digest(f.rename(columns={'a':'b'}))


def test_loader_passes_development_boundary_to_all_readers(tmp_path,monkeypatch):
    provenance=importlib.import_module('c102_provenance');calls=[]
    div=tmp_path/'div.csv'
    div.write_text('godna_korr,last_cum_date,ticker,dps_v_cenah\n1,2021-12-01,T,1\n1,2030-01-01,T,999\n')
    monkeypatch.setitem(provenance.D.PUTI,'dividendy',div)
    def bounded(end):
        assert pd.Timestamp(end)<=pd.Timestamp('2021-12-30');calls.append(end)
        return pd.Series([10.],index=pd.to_datetime(['2021-12-30']))
    def bars(tf,end,*args):
        bounded(end)
        return pd.DataFrame({'ticker':['T'],'vremya':pd.to_datetime(['2021-12-30']),'close':[10.]})
    monkeypatch.setattr(provenance.D,'chitat_bary',bars)
    monkeypatch.setattr(provenance.D,'chitat_imoex',lambda path,end:bounded(end))
    monkeypatch.setattr(provenance.IX,'chitat',lambda path,end:bounded(end))
    monkeypatch.setattr(provenance.D,'stavka',lambda mode:pd.Series([.1]))
    def assemble(bars,imoex,rate,*args,**kwargs):return {'bary':bars,'dividendy':kwargs['dividendy']}
    monkeypatch.setattr(provenance.D,'sobrat_rynok',assemble)
    selected=provenance.load_market()
    assert len(calls)==3
    assert len(selected['dividendy'])==1 and selected['dividendy'].dps.iloc[0]==1.


@pytest.mark.parametrize('module_name',['c100_independent','c101_independent','c102_independent'])
def test_existing_independent_output_refused_before_market_read(tmp_path,monkeypatch,module_name):
    provenance=importlib.import_module('c102_provenance')
    def forbidden():raise AssertionError('market must not be loaded')
    monkeypatch.setattr(provenance,'load_market',forbidden)
    import c_dannye as D
    monkeypatch.setattr(D,'zagruzit',forbidden)
    sentinel=tmp_path/'previous_proof.json';sentinel.write_bytes(b'previous immutable proof')
    monkeypatch.setattr(sys,'argv',['independent','--out',str(tmp_path),'--author','unused.json'])
    with pytest.raises(FileExistsError):importlib.import_module(module_name).main()
    assert sentinel.read_bytes()==b'previous immutable proof'
    assert list(tmp_path.iterdir())==[sentinel]
