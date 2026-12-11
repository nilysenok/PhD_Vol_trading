"""Checker-only fresh worker. All price FDs are artificial tmp files."""
import hashlib
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[3]


def boot(root):
    import s5_1734_r_runtime as R
    root=Path(root).resolve();root.mkdir(exist_ok=True)
    snapshot=R.prepare_source(root/'runtime')
    accepted=ROOT/'data/run/diap_s5_1734_frozen_prepare_03/package_imports.json'
    packages=json.loads(accepted.read_text())
    cold_path=BASE/'s5_1734_r_only_synthetic_proof.json';cold=json.loads(cold_path.read_text())['cold_proof']
    effective={k:v for k,v in cold['compiler']['effective'].items() if k!='CACHE_DIR'}
    config=R.configure_numba(root/'cache/numba','R_ONLY',environ={},context=dict(effective=effective,
        synthetic_proof_sha256=hashlib.sha256(cold_path.read_bytes()).hexdigest(),synthetic_fixture_sha256=cold['context']['fixture_sha256']))
    os.environ.update(config['numba_env'])
    native=R.bootstrap(root/'runtime',snapshot,packages,config)
    return native,config,snapshot


def raw_files(root,native):
    import pandas as pd
    import s5_1734_r_io as IO
    folder=Path(root).parent/('fake_raw_'+Path(root).name);folder.mkdir();routes={}
    times=pd.to_datetime(['2015-01-05 10:00','2015-01-05 19:00','2015-01-06 10:00','2022-01-03 10:00'])
    frame=pd.DataFrame(dict(timestamp=times,open=[100.,100.,102.,99999.],high=[101.,101.,103.,99999.],
        low=[99.,99.,101.,99999.],close=[100.,100.,102.,99999.],volume=[100.,100.,100.,99999.]))
    for ticker in native.D.BUMAGI:
        path=folder/(ticker+'.parquet');frame.to_parquet(path,index=False);routes['M10_'+ticker]=path
    path=folder/'index.parquet'
    pd.DataFrame(dict(begin=times.astype(str),close=[1000.,1000.,1002.,99999.])).to_parquet(path,index=False)
    routes['imoex']=path
    path=folder/'rate.parquet'
    pd.DataFrame(dict(date=pd.to_datetime(['2014-01-01','2017-12-18','2022-01-01']),value=[8.,99.,999.])).to_parquet(path,index=False)
    routes['stavka_cbr']=path
    path=folder/'steps.csv';path.write_text('data_vstupleniya,stavka_pct\n2017-12-18,7.75\n2021-12-30,8.5\n2022-01-01,FUTURE_BAD\n');routes['stavka']=path
    ticker=native.D.BUMAGI[0];path=folder/'div.csv'
    path.write_text('ticker,last_cum_date,dps_v_cenah,godna_korr\n'+
        f'{ticker},2015-01-05,1,1.0\n{ticker},2015-01-05,1.5,1\n{ticker},2015-01-06,2,1\n{ticker},2022-01-01,FUTURE_BAD,1\n')
    routes['dividendy']=path
    path=folder/'goals.csv';path.write_bytes((ROOT/'docs/plany/diap/celi_chestnyj.csv').read_bytes());routes['goals']=path
    return {k:dict(alias=str(p.resolve()),target=str(p.resolve()),identity=IO.identity(p.stat())) for k,p in routes.items()}


def selected_pass(root,native):
    import pandas as pd
    import s5_1734_r_io as IO
    import s5_1734_r_artifacts as A
    folder=Path(root);routes=raw_files(folder,native);calls=[]
    original=IO.read_consistent;genuine=IO.validate_genuine_paths
    def tracked(route,decoder):calls.append(route['target']);return original(route,decoder)
    # This component test isolates canonical routing preflight; actual FD readers are untouched.
    IO.read_consistent=tracked;IO.validate_genuine_paths=lambda *a:None
    try:
        import s5_1734_r_independent_inputs as I
        config=dict(stage='R_ONLY',role='independent',end='2021-12-30',tf='M10',permitted_rezhim='razrabotka',
            tickers=list(native.D.BUMAGI),routes=routes,out=str(folder),goal_sha256=A.sha_file(routes['goals']['target']))
        bundle=I.load_selected(config,native,folder)
    finally:IO.read_consistent=original;IO.validate_genuine_paths=genuine
    assert len(calls)==22 and len(set(calls))==22
    assert set(bundle)=={'market','index_bars','dividends','rate','goals','input_proof','selected_refs'}
    assert len(bundle['index_bars'])==2 and bundle['index_bars'].iloc[-1]==1002.
    assert list(bundle['dividends'].dps)==[1.,1.5,2.]
    assert bundle['rate'].loc['2017-12-18']==.0775 and bundle['rate'].iloc[-1]==.085
    assert len(bundle['selected_refs'])==22
    for ticker,b in bundle['market']['bary'].items():
        assert len(b)==2 and b.vremya.max()<pd.Timestamp('2022-01-01')
    return bundle,dict(pinned_FDs=len(calls),raw_index=2,selected_DPS=3,selected_refs=22)


def poison_native(native):
    def forbidden(*args,**kwargs):raise AssertionError('NATIVE_FINANCIAL_FALLBACK')
    for module,names in ((native.E,('_odin','poschitat','_plecho')),(native.CP,('schitat',)),
        (native.I,('v_dni','sdelki_iz_pozicij')),(native.P,('pokazateli','mera','ryad_portfelya','srez_goda'))):
        for name in names:setattr(module,name,forbidden)


def callback_golden(native):
    import numpy as np
    import pandas as pd
    import s5_1734_r_only_synthetic as S
    import s5_1734_r_only_independent as O
    import s5_1734_r_only_metrics as Q
    import s5_1734_r_independent_contract as C
    import s5_1734_r_independent_evidence as E
    import s5_1734_r_artifacts as A
    market,index,dividends=S.synthetic_market(native);descriptor=C.A.fixed_descriptors()[0]
    goal=C.parse_goals((ROOT/'docs/plany/diap/celi_chestnyj.csv').read_bytes())
    bundle=dict(market=market,index_bars=index,dividends=dividends,rate=market['stavka'],goals=goal,
        input_proof={'market_sha256':A.digest(market)},selected_refs={'synthetic':'no real input'})
    expected=O.evaluate_synthetic_or_selected(market,descriptor['opisanie'],index,native.V.normalizovat,dividends)
    values=Q.summarize(market,expected,goal['S5']);count=[];original=O.evaluate_synthetic_or_selected
    def one(*args,**kwargs):count.append('call');return original(*args,**kwargs)
    O.evaluate_synthetic_or_selected=one;poison_native(native)
    try:actual=E.callback(bundle,descriptor,native);metrics=E.summarize(bundle,actual)
    finally:O.evaluate_synthetic_or_selected=original
    assert count==['call'] and len(actual['children'])==20
    for ticker,p in expected['positions'].items():np.testing.assert_array_equal(actual['positions'][ticker],p)
    E.equal(actual['dni'],expected['dni'],'own days')
    E.compare_metrics(metrics,values)
    assert len(actual['bar_ledger'])==sum(len(b) for b in market['bary'].values())
    assert actual['reconciliation']['netting_saving']>0
    assert actual['selected_input_bindings']==bundle['selected_refs']
    return dict(native_financial_poison=True,reference_calls=1,children=20,
        netting=actual['reconciliation']['netting_saving'],book_rows=len(actual['bar_ledger']),
        W5=metrics['removed_best5'],fixture_market_sha256=A.digest(market))


def stage_config(root,bundle,cache):
    import s5_1734_r_only_fixtures as F
    import s5_1734_r_independent_contract as C
    cfg=F.config_fixture();cfg.update(role='independent',run_id='synthetic-own-stage',out=str(root),source_sha256=C.source_hashes())
    cfg['ledger']=str(ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_independent_S5.csv')
    cfg['cache_context']={k:cache['context'][k] for k in ('effective','synthetic_proof_sha256','synthetic_fixture_sha256')}
    evidence=bundle['input_proof']['inputs'];routes={}
    for key in ('imoex','dividendy','goals',*('M10_'+t for t in cfg['tickers'])):routes[key]=evidence[key]['route']
    routes['stavka_cbr']=evidence['rate']['cbr']['route'];routes['stavka']=evidence['rate']['steps']['route']
    cfg['routes']=routes
    return cfg


def expected_zero_baseline(bundle,native):
    import numpy as np
    import s5_1734_r_only_money as M
    import s5_1734_r_only_metrics as Q
    market=bundle['market'];path={t:np.zeros(len(b)) for t,b in market['bary'].items()}
    zero=M.weighted_children(market['bary'],[path for _ in range(20)])
    values=Q.summarize(market,zero,bundle['goals']['S5'])
    baseline={f'{w}_{k}':native.RE.fmt(f'{w}_{k}',values[w][k]) for w in ('R','R1','R2') for k in native.RE.POKAZ9}
    baseline['R_mera']=native.RE.fmt('R_mera',values['R_mera'])
    return baseline


def saved_stage(root,bundle,native,cache,snapshot):
    import s5_1734_r_independent_run as R
    import s5_1734_r_independent_evidence as E
    import s5_1734_r_artifacts as A
    import s5_1734_r_runtime as B
    import s5_1734_r_io as IO
    root=Path(root);cfg=stage_config(root,bundle,cache);cfg['baseline']=expected_zero_baseline(bundle,native)
    author=root.parent/('absent_author_'+root.name)
    authority=dict(scope='R_ONLY',role='independent',author_pass=dict(out=str(author),result_sha256='a'*64,inputs_sha256='b'*64))
    request=dict(config=cfg,authority=authority,snapshot=snapshot,cache={k:v for k,v in cache.items() if k!='env'})
    A.durable_json(root/'config.json',cfg);A.durable_json(root/'authority.json',authority)
    A.durable_json(root/'worker_request.json',request)
    A.durable_json(root/'inputs.json',dict(input_proof=bundle['input_proof'],selected_refs=bundle['selected_refs']))
    ledger=root.parent/(root.name+'_synthetic_calls.csv');genuine=IO.validate_genuine_paths
    IO.validate_genuine_paths=lambda *args:None # only canonical path preflight isolated; raw readers tested above
    try:result=R.run_schedule(cfg,bundle,native,root,ledger,cfg['baseline'])
    finally:IO.validate_genuine_paths=genuine
    assert result['actual_calls']==22 and all(r['event']=='SUCCESS' for r in result['records'].values())
    A.durable_json(root/'cache_manifest.json',B.cache_manifest(cache,native,bundle['input_proof']['market_sha256']))
    A.durable_json(root/'final_imports.json',B.audit_imports(root/'runtime',snapshot))
    E.seal_evidence(root);verified=E.verify(root)
    assert verified['actual_calls']==22
    assert E.compare_saved(root,author)['status']=='DEFERRED'
    return dict(out=str(root),ledger=str(ledger),author_absent=str(author),verified=verified)


def lifecycle_case(tmp_path,monkeypatch,case):
    import pytest
    import s5_1734_r_independent_run as R
    import s5_1734_r_independent_contract as C
    import s5_1734_r_independent_inputs as I
    import s5_1734_r_runtime as B
    import s5_1734_r_only as A
    root=Path(tmp_path);out=root/'out';cfg=dict(out=str(out),role='independent',run_id='synthetic',packages={})
    args=(root/'SYNTHETIC_NOT_CREATED_approval.json','a'*64,'b'*40,root/'SYNTHETIC_NOT_CREATED_proof.json','c'*64,'d'*40)
    def forbidden(*a,**kw):raise AssertionError('UNAUTHORIZED_FACTORY_OR_FD')
    monkeypatch.setattr(B,'prepare_source',forbidden);monkeypatch.setattr(A,'materialize_inputs',forbidden)
    if case.startswith('launch'):
        monkeypatch.setattr(R,'load_config',lambda p:cfg)
        if case=='launch_existing':
            out.mkdir();(out/'sentinel').write_bytes(b'immutable')
            monkeypatch.setattr(R,'authorize',lambda *a:dict(role='independent',scope='R_ONLY'))
            with pytest.raises(FileExistsError):R.launch(root/'not_created_config',*args)
            assert list(out.iterdir())==[out/'sentinel'] and (out/'sentinel').read_bytes()==b'immutable'
        else:
            def deny(*a):raise PermissionError('synthetic denied authority')
            monkeypatch.setattr(R,'authorize',deny)
            with pytest.raises(PermissionError):R.launch(root/'not_created_config',*args)
            assert not out.exists()
        return
    out.mkdir();(out/'config.json').write_text(json.dumps(cfg))
    request=dict(config=cfg,snapshot={},cache={});path=root/'synthetic_request.json';path.write_text(json.dumps(request))
    monkeypatch.setattr(C,'validate_config',lambda v:v)
    monkeypatch.setattr(C,'authorize',lambda *a:dict(scope='R_ONLY',role='independent'))
    monkeypatch.setattr(R,'validate_request',lambda *a:None)
    monkeypatch.setattr(I,'load_selected',forbidden)
    if case=='worker_bootstrap':
        def fail(*a):raise ValueError('synthetic bootstrap before FD')
        monkeypatch.setattr(B,'bootstrap',fail)
        with pytest.raises(ValueError,match='before FD'):R.worker(path,*args)
        failure=json.loads((out/'worker_failure.json').read_text())
        assert failure['actual_calls']==0 and 'before FD' in failure['traceback']
        assert failure['financial_START_added'] is False and not (out/'outcomes.jsonl').exists()
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        with pytest.raises(ValueError):R.worker(path,*args)
        assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    else:
        marker=case.removeprefix('worker_');(out/marker).write_bytes(b'immutable prior marker')
        monkeypatch.setattr(B,'bootstrap',forbidden)
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        with pytest.raises(ValueError):R.worker(path,*args)
        assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}


def native_author(root,own,output):
    import s5_1734_r_only as R
    import s5_1734_r_io as IO
    import s5_1734_r_artifacts as A
    root=Path(root).resolve();own=Path(own).resolve();native,cache,snapshot=boot(root)
    import pandas as pd
    selected=json.loads((own/'inputs.json').read_text());refs=selected['selected_refs']
    def table(key):
        frame=pd.read_parquet(own/refs[key]['path']);schema=refs[key]['schema']
        return frame.iloc[:,0].rename(schema['name']) if schema['type']=='Series' else frame
    bars=pd.concat([table('M10_'+t) for t in native.D.BUMAGI],ignore_index=True)
    market=native.D.sobrat_rynok(bars,table('index_days'),table('rate'),'M10','razrabotka','2021-12-30',
        hashi=selected['input_proof']['selected_sha256'],dividendy=table('dividends'),indeks=table('index_bars'))
    target=root/'runtime/docs/plany/diap/celi_chestnyj.csv';target.parent.mkdir(parents=True)
    target.write_bytes((own/refs['goals']['path']).read_bytes())
    cfg=json.loads((own/'config.json').read_text());cfg.update(run_id='synthetic-native-author',out=str(root))
    A.durable_json(root/'inputs.json',selected['input_proof']);genuine=IO.validate_genuine_paths
    IO.validate_genuine_paths=lambda *args:None
    try:result=R.run_schedule(cfg,market,native,root,root.parent/(root.name+'_calls.csv'),cfg['baseline'])
    finally:IO.validate_genuine_paths=genuine
    assert result['actual_calls']==22 and all(r['event']=='SUCCESS' for r in result['records'].values())
    assert A.verify_artifacts(root)['actual_calls']==22
    Path(output).write_text(json.dumps(dict(author=str(root),result_sha256=A.sha_file(root/'result.json'),inputs_sha256=A.sha_file(root/'inputs.json'),synthetic_only=True)))


def paired_compare(own,author_info):
    from contextlib import contextmanager
    import s5_1734_r_independent_evidence as E
    import s5_1734_r_artifacts as A
    own=Path(own)
    @contextmanager
    def attached():
        names=('authority.json','worker_request.json','root_evidence.json')
        previous={n:(own/n).read_bytes() for n in names}
        try:
            authority=json.loads(previous['authority.json']);authority['author_pass'].update(out=author_info['author'],result_sha256=author_info['result_sha256'],inputs_sha256=author_info['inputs_sha256'])
            (own/'authority.json').write_bytes(A.canonical(authority))
            request=json.loads(previous['worker_request.json']);request['authority']=authority
            (own/'worker_request.json').write_bytes(A.canonical(request))
            seal=json.loads(previous['root_evidence.json'])
            for name in ('authority.json','worker_request.json'):seal['artifacts'][name]=A.sha_file(own/name)
            (own/'root_evidence.json').write_bytes(A.canonical(seal))
            yield
        finally:
            for name,data in previous.items():(own/name).write_bytes(data)
    return attached()


def mismatched_author_quantity(own,info,monkeypatch,kind):
    import pytest
    import numpy as np
    import pandas as pd
    import s5_1734_r_independent_evidence as E
    import s5_1734_r_artifacts as A
    own,author=Path(own),Path(info['author']);folder=author/'01'
    payload=json.loads((folder/'payload.json').read_text())
    key=payload['children'][0]['positions']['AFLT'] if kind=='child' else payload['pozicii'] if kind=='timestamp' else payload['dni'] if kind=='net' else payload['sdelki']
    path=folder/key['artifact'];before=path.read_bytes();original=A.verify_artifacts
    monkeypatch.setattr(A,'verify_artifacts',lambda p:dict(status='isolated author integrity') if Path(p).resolve()==author else original(p))
    try:
        if kind=='child':
            value=np.load(path,allow_pickle=False);value[0]=1.
            with path.open('wb') as stream:np.save(stream,value,allow_pickle=False)
        else:
            value=pd.read_parquet(path)
            if kind=='timestamp':value.loc[0,'vremya']+=pd.Timedelta(minutes=10)
            elif kind=='net':value.loc[0,'net']+=.01
            else:value=pd.DataFrame(dict(ticker=['AFLT'],vhod=[pd.Timestamp('2015-01-05 10:00')],vyhod=[pd.Timestamp('2015-01-06 10:00')],ves=[.037],rezultat=[.01]))
            value.to_parquet(path,index=False)
        with paired_compare(own,info):
            with pytest.raises(ValueError):E.compare_saved(own,author)
    finally:path.write_bytes(before)


def main(root,output):
    root=Path(root).resolve();native,cache,snapshot=boot(root)
    bundle,inputs=selected_pass(root,native)
    callback=callback_golden(native)
    stage=saved_stage(root,bundle,native,cache,snapshot)
    Path(output).write_text(json.dumps(dict(synthetic_only=True,input_check=inputs,callback_check=callback,saved_stage=stage),default=str))


if __name__=='__main__':
    sys.path.insert(0,str(BASE))
    if sys.argv[1]=='--native-author':native_author(sys.argv[2],sys.argv[3],sys.argv[4])
    else:main(sys.argv[1],sys.argv[2])
