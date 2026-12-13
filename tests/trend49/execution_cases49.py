"""One actual fabricated full-source eight-point execution; no external datasets."""
import copy,hashlib,json
import numpy as np
import pandas as pd
import pytest
from .fixtures_runtime49 import bundle49,bind_writers,wide49


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@pytest.fixture(scope='module')
def executed49(api,tmp_path_factory):
    """Real producer/router, actual M, stats, native saves and terminal ledger."""
    from _pytest.monkeypatch import MonkeyPatch
    patch=MonkeyPatch()
    try:
        cel=bind_writers(api,tmp_path_factory.mktemp('actual_fake49')/'cel',patch)
        bundle,rate=bundle49(api,full=True)
        controls=[api['G48'].S3H,api['G48'].S4X,api['G48'].S4W,api['G48'].CONTROL,
            api['G48'].make48('G48A',2,1).name,api['G48'].make48('G48A',2,1).name[:-3]]
        for name in controls:
            # Authentic old router on the same fabricated source, no raw-file loader.
            wc,wn=api['R13'].wides13(bundle,api['G48'].all_by_name48()[name])
            api['R'].save_series(cel/name/'daily.parquet',wc,wn)
        preserved={n:digest(cel/n/'daily.parquet') for n in controls}
        previous=pd.DataFrame(columns=api['R9'].COLS9)
        ledger=api['RUN'].development_ledger49(bundle,rate,path=cel/'attempts49.jsonl',run_id='synthetic_full_source_8')
        def sink(pt,wc,wn):api['R'].save_series(cel/pt.name/'daily.parquet',wc,wn)
        frame,stats,selection=api['RUN'].run_krug49(bundle,rate,previous,0.,log=lambda *a:None,ledger=ledger,series_sink=sink)
        assert len(frame)==8, 'intended unit-valid success fixture must genuinely complete all8'
        selection.to_csv(cel/'selection49.csv',index=False)
        (cel/'vol_krug49.json').write_text(json.dumps(stats,allow_nan=False))
        (cel/'control49.json').write_text(json.dumps(api['CMD'].measure_control(),allow_nan=False))
        yield dict(cel=cel,bundle=bundle,rate=rate,ledger=ledger,frame=frame,stats=stats,selection=selection,
            controls=controls,preserved=preserved)
        assert {n:digest(cel/n/'daily.parquet') for n in controls}==preserved
    finally:
        patch.undo()


def test_actual8_real_native_sink_terminal_and_no_old_control_changes(api,executed49):
    x=executed49;events=[json.loads(line) for line in x['ledger'].path.read_text().splitlines()]
    assert sum(e['status']=='started' for e in events)==8
    assert len(events)==16 and all(e['status'] in ('started','completed','blocked_unit') for e in events)
    status=json.loads((x['cel']/'outcomes49.json').read_text())
    assert len(x['frame'])==status['completed_points']
    assert list(x['frame'].name)==status['completed_names']
    assert len(status['blocked_points'])+len(x['frame'])==8
    for p in api['G'].krug49():
        path=x['cel']/p.name/'daily.parquet'
        assert path.exists()==(p.name in status['completed_names'])
        if path.exists():api['RUN'].validate_native49(*api['R'].load_series(path))
    api['RUN'].validate_saved_outcomes49(status,list(x['frame'].name))
    assert {n:digest(x['cel']/n/'daily.parquet') for n in x['controls']}==x['preserved']


def test_actual_diagnostics_outer2_internal2_and_all_cap_fields(api,executed49):
    for name,s in executed49['stats'].items():
        assert s['book_count']==2 and s['anchor_internals']['book_count']==2
        assert len(s['maxn_by_book'])==2 and max(s['maxn_by_book'])<=3 and s['maxn']<=3
        assert s['nominal_legacy_scale']==17/3
        for key in ('desired_weight_max','actual_bar_weight_max','actual_pp_weight_max'):
            assert np.isfinite(s[key]) and s[key]<=.5+1e-9
        for key in ('desired_weight_sum_max','actual_bar_weight_sum_max','actual_pp_weight_sum_max'):
            assert np.isfinite(s[key]) and s[key]<=1+1e-9


def test_real_saved_selection_DOC_and_calltime_namespace(api,executed49):
    x=executed49;frame=api['PICK'].load_selection49(x['cel']/'selection49.csv')
    assert frame.name.tolist()==x['selection'].name.tolist()
    assert api['CMD']._outcomes(x['frame'])['completed_names']==frame.name.tolist()
    text=api['DOC'].build(x['frame'])
    assert '49' in text
    assert 'UNKNOWN' in text or len(frame)==8
    assert api['RUN'].saved_paths49()['DOC49']==x['cel'].parent/'CEL_KRUG49.md'


def test_actual_append8_prefix_atomic_repeat_stale_and_malformed(api,executed49,tmp_path):
    x=executed49;frame=x['frame'].copy()
    # This is a storage protocol fixture, not authentic historical financial rows.
    template=frame.iloc[:2].copy()
    if len(template)!=2:raise AssertionError('need two genuinely completed fabricated points for append probe')
    points=[p for p in api['G48'].krug48() if p.fam.rstrip('0')=='G48A']
    assert len(points)==8 and all(set(api['G48'].neighbours_names(p.name))<=set(q.name for q in points) for p in points)
    old=pd.DataFrame([{**template.iloc[0].to_dict(),'num':i,'name':p.name,'fam':p.fam,'base':p.base,
        'krug':48,'strat':p.strat,'tf':p.tf_label,'params':p.params,'sides':'L','filt':p.filt,
        'a':p.a,'b':p.b,'wts':p.wts} for i,p in enumerate(points,1)])[frame.columns]
    frame.loc[:,'num']=np.arange(len(old)+1,len(old)+len(frame)+1)
    path=tmp_path/'registry.csv';old.to_csv(path,index=False);before=path.read_bytes()
    api['CMD'].append49(frame,path,before);after=path.read_bytes()
    assert after.startswith(before) and len(pd.read_csv(path))==len(old)+len(frame)
    for snapshot in (before,after):
        with pytest.raises(ValueError):api['CMD'].append49(frame,path,snapshot)
        assert path.read_bytes()==after
    for key,value in [('num',90000),('name',frame.name.iloc[0]),('fam','WRONG'),('ret_k',np.nan),('krug',48)]:
        bad=frame.copy();bad.loc[bad.index[-1],key]=value
        fresh=tmp_path/(key+'.csv');fresh.write_bytes(before)
        with pytest.raises((ValueError,SystemExit,KeyError)):api['CMD'].append49(bad,fresh,before)
        assert fresh.read_bytes()==before


def test_real_sink_exception_aborts_and_never_unit_completes(api,tmp_path,monkeypatch):
    cel=bind_writers(api,tmp_path/'sinkcel',monkeypatch);bundle,rate=bundle49(api,full=True)
    reference=api['R13'].wides13(bundle,api['G48'].all_by_name48()[api['G'].CONTROL])
    api['R'].save_series(cel/api['G'].CONTROL/'daily.parquet',*reference)
    ledger=api['RUN'].development_ledger49(bundle,rate,path=cel/'attempts49.jsonl',run_id='sink_abort')
    real=api['R13'].wides13;calls=[]
    def counted(*a,**kw):
        if a[1].name in {p.name for p in api['G'].krug49()}:calls.append(a[1].name)
        return real(*a,**kw)
    monkeypatch.setattr(api['R13'],'wides13',counted)
    sinks=[]
    def fail(pt,*a):
        sinks.append(pt.name)
        raise RuntimeError('synthetic sink failure')
    with pytest.raises(RuntimeError,match='sink failure'):
        api['RUN'].run_krug49(bundle,rate,pd.DataFrame(columns=api['R9'].COLS9),0.,ledger=ledger,series_sink=fail,log=lambda *a:None)
    events=[json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert len(calls)==1 and sinks==calls and [e['status'] for e in events]==['started']
    assert not (cel/'outcomes49.json').exists()


def test_original_invalid_fullsource_IRAO_carry_remains_named_actual_negative(api):
    # The original failed success fixture is retained exactly as a negative.
    bundle,_=bundle49(api,full=True,unit_valid=False)
    pt=api['G48'].make48('G48A',2,1)
    with pytest.raises(api['A48'].UnitRefusal48) as error:
        api['A48'].book_grid48(bundle.market('dv'),pt,{})
    record=api['A48'].validate_refusal48(error.value.record,True)
    assert record['code']=='unpriceable_actual_carry'
    assert record['evidence']['ticker']=='IRAO'
    assert any(v['day']=='2015-01-20' and v['exposure']!=0 for v in record['evidence']['issues'])


def test_revised_success_source_retains_history_and_original_phase_is_unit_valid(api,executed49):
    bundle=executed49['bundle'];mk=bundle.market('dv')
    assert str(mk.bars['H1']['IRAO'].day[0])=='2014-01-02'
    assert str(mk.bars['H1']['IRAO'].day[-1])=='2021-12-30'
    b=mk.bars['H1']['IRAO'];t=api['S'].teacher49(mk,'IRAO',{})
    window=(b.day>=np.datetime64('2015-01-16'))&(b.day<=np.datetime64('2015-01-21'))
    assert not t['h1_raw'][window].any()
    valid=api['U'].phase_units44(t['h1_raw'],b.day,'IRAO')
    assert (t['h1_raw']&~valid).sum()==0
