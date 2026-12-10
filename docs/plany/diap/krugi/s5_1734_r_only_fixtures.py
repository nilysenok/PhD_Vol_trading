"""Pure metadata fixture. No directories, aliases or price FDs are created."""
import importlib
import copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]

def module(suffix):
    return importlib.import_module("s5_1734_r_"+suffix)

def config_fixture():
    O=module('only');A=module('artifacts')
    out=ROOT/'data/run/diap_s5_1734_R_SYNTHETIC_CONFIG_NOT_CREATED'
    descriptors=O.fixed_descriptors();routes={}
    for key,relative in O.relative_inputs().items():
        alias=ROOT/relative if key=='goals' else out/'runtime'/relative
        routes[key]=dict(alias=str(alias),target=str((ROOT/relative).resolve()),
            identity=dict(dev=1,ino=2,size=3,mtime_ns=4))
    names=('sharpe_ew','sharpe_ew_252','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct',
        'ekspoziciya_pct','sdelok_vhodov_v_god','n_dnej','vhodov')
    return dict(schema=1,stage='R_ONLY',role='author',run_id='synthetic-config-never-execute',
        canonical_root=str(ROOT),canonical_branch='gl3-v-diap',revision=O.REV,engine_sha256=O.ENGINE_SHA,
        closure_sha256=O.ENGINE_CLOSURE_SHA,descriptor_sha256=A.sha_json(descriptors),descriptors=descriptors,
        size=.74,K=20,permitted_rezhim='razrabotka',tf='M10',end='2021-12-30',windows=copy.deepcopy(O.WINDOWS),
        tickers=list(O.TICKERS),routes=routes,out=str(out),ledger=str(ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_S5.csv'),
        packages=O.package_imports(),cache_context={},goal_sha256=A.sha_file(ROOT/'docs/plany/diap/celi_chestnyj.csv'),
        source_sha256=O.source_hashes(),baseline={**{f'{w}_{k}':'-' for w in O.WINDOWS for k in names},'R_mera':'-'})


def phase_case(tmp_path,monkeypatch,case):
    import pytest
    import json
    O=module('only');A=module('artifacts');out=tmp_path/'out';out.mkdir()
    if case=='claim':
        O.claim_worker(out,{'synthetic':True},'run')
        hashes={p.name:A.sha_file(p) for p in out.iterdir()}
        with pytest.raises(ValueError):O.claim_worker(out,{'synthetic':True},'run')
        assert hashes=={p.name:A.sha_file(p) for p in out.iterdir()} and not (out/'outcomes.jsonl').exists()
    elif case=='markers':
        names=('result.json','outcomes.jsonl','inputs.json','worker_failure.json','launch_failure.json','worker_claim.json','worker_finished.json','launch_finished.json')
        for name in names:
            folder=out/name.replace('.','_');folder.mkdir();marker=folder/name;marker.write_bytes(b'old immutable sentinel')
            with pytest.raises(ValueError):O.claim_worker(folder,{},'run')
            assert list(folder.iterdir())==[marker] and marker.read_bytes()==b'old immutable sentinel'
    elif case=='phase':
        for n in (0,1):
            folder=out/str(n);folder.mkdir();outcomes=folder/'outcomes.jsonl'
            if n:outcomes.write_text(json.dumps({'event':'START'})+'\n')
            before=outcomes.read_bytes() if n else None
            try:raise ValueError('synthetic bootstrap origin')
            except ValueError as error:O.phase_failure(folder,'worker',error)
            result=json.loads((folder/'worker_failure.json').read_text())
            assert result['actual_calls']==n and result['financial_START_added'] is False
            assert 'synthetic bootstrap origin' in result['traceback']
            assert (outcomes.read_bytes() if outcomes.exists() else None)==before
    elif case=='launch':
        marker=out/'sentinel';marker.write_bytes(b'old output')
        config=tmp_path/'config.json';config.write_text('{}')
        monkeypatch.setattr(O,'validate_config',lambda c:dict(out=str(out)))
        monkeypatch.setattr(O,'authorize',lambda *a:dict(scope='SYNTHETIC'))
        def forbidden(*a,**kw):raise AssertionError('source preparation after existing-out denial')
        monkeypatch.setattr(module('runtime'),'prepare_source',forbidden)
        with pytest.raises(FileExistsError):O.launch(config,None,None,None)
        assert list(out.iterdir())==[marker] and marker.read_bytes()==b'old output'
    elif case=='worker':
        request=dict(config=dict(out=str(out),run_id='synthetic',packages={}),snapshot={},cache={})
        path=tmp_path/'request.json';path.write_text(json.dumps(request))
        (out/'config.json').write_text(json.dumps(request['config']))
        monkeypatch.setattr(O,'validate_config',lambda c:c)
        monkeypatch.setattr(O,'authorize',lambda *a:dict(scope='SYNTHETIC'))
        monkeypatch.setattr(O,'validate_request',lambda *a:None)
        def failure(*a):raise ValueError('synthetic bootstrap before FD')
        monkeypatch.setattr(module('runtime'),'bootstrap',failure)
        with pytest.raises(ValueError,match='before FD'):O.worker(path,None,None,None)
        record=json.loads((out/'worker_failure.json').read_text())
        assert record['actual_calls']==0 and (out/'worker_claim.json').exists()
        assert not (out/'inputs.json').exists() and not (out/'outcomes.jsonl').exists()
    else:raise AssertionError('Unknown pure lifecycle case')
