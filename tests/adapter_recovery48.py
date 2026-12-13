"""Test-only recovery API adapter. Producer implementation is not inspected.
Original195-pack adapter bytes remain unchanged; strict12-row metadata shim
replaces only its old11-row manifest verifier. Market/ROOT guards stay active.
"""
import hashlib,json,os
from pathlib import Path
import pytest
import adapter48 as A

OWNED12=frozenset(name+'.py' for name in (*A.OVERLAY,'cel_resume48'))
assert len(OWNED12)==12


_strict_installed_or_private_checker=A._check_source_pins


def check_recovery_source_pins():
    # The new genuine-copy adapter48 handles canonical ROOT12 and private12.
    # Keep one strict authority; never restore the historical no-ENV bypass.
    return _strict_installed_or_private_checker()


# Test helper metadata adaptation only; never patch a production strategy.
A._check_source_pins=check_recovery_source_pins


def module(name):
    check_recovery_source_pins()
    return A.module(name)


@pytest.fixture(scope='session',autouse=True)
def recovery_source_frozen():
    check_recovery_source_pins()
    yield
    check_recovery_source_pins()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False,indent=2)+'\n')
    return dict(path=str(path),sha256=sha(path))


def proof_sources(base,version,current):
    """Inert UNIT-only proof metadata. These .py sentinels are NEVER imported.
    Actual tested producer is separately authenticated by strict12SOURCE guard.
    """
    root=base/('current_impl' if current else 'old_impl');root.mkdir()
    names=sorted(OWNED12-({'cel_resume48.py'} if not current else set()))
    rows=[];files={}
    for name in names:
        body='# inert unit-proof sentinel; never imported\nVALUE=1\n'
        if name=='cel_sel48.py':
            value='float(100*(gain/den))' if current else 'float(100*gain/den)'
            body='def rsi_values(close,n,pair_valid=None):\n    gain=1.;den=1.\n    v='+value+'\n    return v\n'
        path=root/name;path.write_text(body);h=sha(path);files[str(path)]=h
        rows.append(dict(path='scripts/trend/'+name,source=str(path),before=None,after=h,lines=len(body.splitlines())))
    shared=base/'shared_ancestor.py'
    if not shared.exists():shared.write_text('# inert shared proof node, never imported\nVALUE=1\n')
    files[str(shared)]=sha(shared)
    # Old ROOT5 before bytes are common dependencies. They will be replaced
    # by installed private12 after resume; explicit old-before aliases are needed.
    installed=base/'installed'/'scripts'/'trend';installed.mkdir(parents=True,exist_ok=True)
    for name in ('cel_bd.py','cel_cmdlate.py','cel_sel25.py','cel_vorota.py','cel_wrt.py'):
        path=installed/name
        if not path.exists():path.write_text('# inert original ROOT baseline, never imported\nVALUE=0\n')
        files[str(path)]=sha(path)
    source=write_json(base/('current_source.json' if current else 'old_source.json'),dict(version=version,files=files))
    manifest=write_json(root/'FILES.json',dict(rows=rows))
    return root,source,manifest,files


def make_case(tmp_path,monkeypatch):
    """Physical toy17+new32 recovery, real constructor/input/plan validators.
    No saved actual native payload or source implementation is inspected.
    """
    import shutil
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from runtime_fixtures48 import market17
    import oracle_recovery48 as O
    RUN=module('cel_run48');G=module('cel_grid48');RES=module('cel_resume48')
    U=module('cel_unit44');M=module('cel_metr');R9=module('cel_run9')
    old=tmp_path/'original_failed';out=tmp_path/'resumed';old.mkdir();out.mkdir()
    proof=tmp_path/'proof';proof.mkdir()
    monkeypatch.setattr(RUN.R,'CEL',out)
    for attr,leaf in [('OUTCOMES48','outcomes48.json'),('CENSUS48','terminal_census48.json'),('SELECTION48','selection48.csv'),('VOL48','vol_krug48.json')]:
        monkeypatch.setattr(RUN,attr,out/leaf)
    mk=market17(220)
    svod=pd.DataFrame({'ticker':['AFLT'],'record':pd.to_datetime(['2017-05-01']),'dps':[1.],
                       'announce':pd.to_datetime([None]),'godna':[1],'godna_korr':[1]})
    bundle=SimpleNamespace(mode='razrabotka',mk=mk,svod=svod,market=lambda kind:mk)
    rate=mk.rate;inputs=RUN.input_state48(bundle,rate)
    old_input=write_json(proof/'old_inputs.json',inputs);new_input=write_json(proof/'current_inputs.json',inputs)
    oldroot,oldsource,oldfiles,oldgraph=proof_sources(proof,U.VERSION,False)
    newroot,newsource,newfiles,newgraph=proof_sources(proof,U.VERSION,True)
    names=[p.name for p in G.krug48()]
    assert names==[n for n,_ in O.catalogue()]
    dates=np.array(['2017-01-02','2017-01-03'],dtype='datetime64[D]')
    def wide():
        z=np.zeros((2,17))
        return M.Wide(dates.copy(),z.copy(),z.copy(),z.copy(),z.copy(),z.copy(),np.ones((2,17),bool),scale=17/3)
    # Fixture construction only; guard against any producer reuse-write starts later.
    saved={};copied={};copy_rows=[]
    for name in names[:8]:
        source=old/name/'daily.parquet';target=out/name/'daily.parquet'
        RUN.R.save_series(source,wide(),wide());target.parent.mkdir(parents=True);shutil.copyfile(source,target)
        saved[name]=dict(path=str(source),sha256=sha(source),bytes=source.stat().st_size)
        copied[name]=dict(path=str(target),sha256=sha(target))
        copy_rows.append(dict(source=str(source),target=str(target),sha256=sha(source)))
    reference=None;control_hashes={}
    for i,name in enumerate([G.CONTROL]+['unit_control_'+str(j) for j in range(1,6)]):
        source=old/name/'daily.parquet';target=out/name/'daily.parquet'
        RUN.R.save_series(source,wide(),wide());target.parent.mkdir(parents=True);shutil.copyfile(source,target)
        control_hashes[name]=sha(source);copy_rows.append(dict(source=str(source),target=str(target),sha256=sha(source)))
        if i==0:reference=dict(path=str(target),sha256=sha(target))
    assert O.check_copies(old,out,copy_rows)==14
    old_ledger=old/'attempts48.jsonl';events=[]
    def event(n,status):
        return dict(time_utc='2026-12-13T00:00:00Z',run_id='toy_original_failed',point_name=n,
                    mode='razrabotka_full17_close_next',sourceSHA=oldsource['sha256'],inputSHA=old_input['sha256'],status=status,reason='')
    for n in names[:8]:events.extend([event(n,'started'),event(n,'completed')])
    events.append(event(names[8],'started'))
    old_ledger.write_text('\n'.join(json.dumps(r,sort_keys=True) for r in events)+'\n')
    aliases={};canonical={};frozen={**oldgraph,oldfiles['path']:oldfiles['sha256'],oldsource['path']:oldsource['sha256'],old_input['path']:old_input['sha256']}
    frozen.update({v['path']:v['sha256'] for v in saved.values()})
    for item in copy_rows[8:]:frozen[item['source']]=item['sha256']
    for i in range(14):
        logical=old/'canonical'/('doc'+str(i)+'.md');snapshot=old/'sealed'/('doc'+str(i)+'.md')
        logical.parent.mkdir(exist_ok=True);snapshot.parent.mkdir(exist_ok=True)
        raw=('sealed original canonical '+str(i)).encode();snapshot.write_bytes(raw);logical.write_bytes(b'changed canonical after failure')
        h=sha(snapshot);frozen[str(logical)]=h;aliases[str(logical)]=str(snapshot)
        canonical[str(logical)]=dict(snapshot=str(snapshot),sha256=h,was_in_MF50db_frozen=True)
    mf=write_json(old/'MANIFEST.json',dict(frozen=frozen,control_series_sha256=control_hashes))
    terminal=write_json(old/'terminal_state.json',dict(completed=False,frozen_before_after_exact=True,runtime_manifest_sha256=mf['sha256']))
    seal=write_json(old/'ORIGINAL_FAILURE_SEAL.json',dict(
        kind='ORIGINAL_FAILED48_ENGINEERING_METADATA_SEAL_NOT_RESUME_GO',original_MF_path=mf['path'],original_MF_sha256=mf['sha256'],
        old_terminal_path=terminal['path'],old_terminal_sha256=terminal['sha256'],old_terminal_completed=False,old_terminal_frozen_at_failure=True,
        ledger_path=str(old_ledger),ledger_sha256=sha(old_ledger),events=17,actual_started_events=9,completed_unique_names=names[:8],
        failed_pending_ninth=names[8],blocked_unit=0,saved_native8=saved,canonical_before_changes=canonical,
        baseline_attempts=2729,actual_attempts_after_failure=2738,remaining_order=names[8:],remaining_declared_names=16,
        attempts_if_remaining16_all_started=2754,actual_start_events_if_finished=25,unique_names_if_finished=24))
    plan=write_json(proof/'PLAN.json',dict(version='recovery48-plan-v1',protocol_sha256='51ba66bd0911c74e74acc75a709bc5fd212d0b860206eca8b8b6cce2c132b2de',
        science_sha256='8272049543f3c986f8cf08708beb6675b060df637f50aa419e92ca3b025761bf',
        original=dict(seal=seal,source_manifest=oldsource,input_manifest=old_input,source_files=oldfiles,impl_root=str(oldroot)),
        current=dict(source_manifest=newsource,input_manifest=new_input,source_files=newfiles,impl_root=str(newroot)),
        reused_native=copied,reference=reference,aliases=aliases))
    ledger=RUN.AttemptLedger48(out/'attempts48_resumed.jsonl','toy_current_resume',newsource['path'],new_input['path'])
    ledger.assert_inputs(bundle,rate)
    previous=pd.DataFrame(columns=R9.COLS9)
    return SimpleNamespace(RUN=RUN,G=G,RES=RES,bundle=bundle,rate=rate,ledger=ledger,previous=previous,old=old,out=out,
        plan=Path(plan['path']),plan_sha=plan['sha256'],names=names,wide=wide,old_ledger=old_ledger,old_ledger_sha=sha(old_ledger),
        installed=proof/'installed'/'scripts'/'trend',copy_rows=copy_rows,aliases=aliases,source_old=oldsource,source_new=newsource,oldfiles=oldfiles,newfiles=newfiles)


def execute_case(case,monkeypatch,fault=None,blocked=False):
    """Actual resume entrypoint, fake model outputs, real native/ledger validators."""
    from test_trend_cel48_storage import fake_financial_context
    RUN=case.RUN;S=module('cel_sel48');U=module('cel_unit44')
    finished,_=fake_financial_context(RUN,case.bundle,monkeypatch)
    # Complete synthetic aggregate columns for finishing the whole table, not
    # the early-abort195 fixtures. No assertion about real financial metrics.
    reserved={'num','name','strat','tf','params','sides','filt','a','b','krug','fam','base','wts','dd_port'}
    metrics={k:0. for k in module('cel_run9').COLS9 if k not in reserved}
    for key in metrics:
        if 'sharpe' in key:metrics[key]=1.
        elif key.startswith('ret'):metrics[key]=20.
        elif key in ('wr','wr_t'):metrics[key]=53.
    metrics['admitted']=True
    monkeypatch.setattr(RUN.R6,'eval6',lambda *a,**kw:metrics.copy())
    case.models=[];case.sinks=[];case.finished=finished;case.produced={}
    original_save=RUN.R.save_series
    reuse=set(case.names[:8]);remaining=case.names[8:]
    def forbidden(*a,**kw):raise AssertionError('reuse/control reached monetary reconstruction')
    monkeypatch.setattr(RUN.R13,'wides_on',forbidden)
    monkeypatch.setattr(RUN.M,'bar_series',forbidden)
    def save(path,wc,wn):
        if Path(path).parent.name in reuse or Path(path).parent.name==case.G.CONTROL:
            raise AssertionError('sealed reused/control native was rewritten')
        return original_save(path,wc,wn)
    monkeypatch.setattr(RUN.R,'save_series',save)
    def typed():
        from test_trend_cel48_partial import cash_proof
        record=cash_proof(S);return S.UnitRefusal48(record['code'],record['evidence'])
    def model(bundle,point):
        name=point.name
        assert name in remaining and name not in case.models
        latest=json.loads(case.ledger.path.read_text().splitlines()[-1])
        assert latest['status']=='started' and latest['point_name']==name
        case.models.append(name)
        if len(case.models)==1:
            if fault=='model_ordinary':raise RuntimeError('ordinary model error')
            if fault=='model_generic_unit':raise U.UnitPricingError('not a proved needed unit refusal')
            if blocked:raise typed()
        pair=(case.wide(),case.wide());case.produced[name]=pair;return pair
    monkeypatch.setattr(RUN.R13,'wides13',model)
    def sink(point,wc,wn):
        name=point.name
        assert name not in reuse and name not in case.sinks and name in finished
        assert (wc is case.produced[name][0]) and (wn is case.produced[name][1])
        assert json.loads(case.ledger.path.read_text().splitlines()[-1])['status']=='started'
        case.sinks.append(name)
        if len(case.sinks)==1:
            if fault=='sink_ordinary':raise RuntimeError('ordinary sink error')
            if fault=='sink_typed':raise typed()
        save(case.out/name/'daily.parquet',wc,wn)
    return case.RES.resume_krug48(case.bundle,case.rate,case.previous,51.882352941176464,
        recovery_plan=case.plan,ledger=case.ledger,series_sink=sink,log=lambda *a:None)


def reference_cases(tmp_path,monkeypatch):
    import numpy as np
    from test_trend_cel48_storage import context,fake_financial_context
    RUN=module('cel_run48');G=module('cel_grid48');M=module('cel_metr')
    bundle,rate,_=context(RUN,tmp_path,'alignment_toy')
    fake_financial_context(RUN,bundle,monkeypatch)
    monkeypatch.setattr(RUN.M,'rows_of',lambda w,*a,**kw:w.dates>=np.datetime64('2015-01-05'))
    def forbidden(*a,**kw):raise AssertionError('model or monetary reconstruction in row-only evaluator')
    monkeypatch.setattr(RUN.R13,'wides13',forbidden);monkeypatch.setattr(RUN.R13,'wides_on',forbidden);monkeypatch.setattr(RUN.M,'bar_series',forbidden)
    ds=np.array(['2014-12-29','2014-12-30','2015-01-05','2015-01-06'],dtype='datetime64[D]')
    def w(days,scale=1.):
        n=len(days);z=np.zeros((n,17));g=np.full((n,17),.01*scale)
        return M.Wide(days.copy(),z.copy(),g,z.copy(),z.copy(),z.copy(),np.ones((n,17),bool),scale=17/3)
    return RUN,G,bundle,rate,w(ds),w(ds),w(ds,2.),w(ds[2:],2.),w(ds[2:3],2.)


def portable_composite48(source_cel,target_cel):
    """Prepare genuine COPY metadata, never fabricate a financial row/namespace.

    Call only after genuine ROOT outcome validation and separate integration GO.
    Hash-bound objects are copied verbatim; only COPY outcome/census aliases are
    amended. One-hop resolution preserves oldROOT5 versus currentprivate12.
    No producer code, raw market parser or monetary function is called here.
    """
    import shutil
    source=Path(source_cel).resolve();target=Path(target_cel).resolve()
    if source==target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError('genuine proof COPY must be separate from original CEL')
    if target.is_relative_to(A.ROOT) or A.ROOT.is_relative_to(target):
        raise ValueError('genuine proof COPY may not write ROOT or its ancestor')
    out=json.loads((source/'outcomes48.json').read_text())
    census=json.loads((source/'terminal_census48.json').read_text())
    if out.get('version')!='composite-recovery48-v1' or out.get('completed') is not True or 'completed' in census or census.get('status')!='TERMINAL_CENSUS_UNFINALIZED':
        raise ValueError('explicit composite and unfinalized source census required')
    if {k:v for k,v in out.items() if k!='completed'}!={k:v for k,v in census.items() if k!='status'}:
        raise ValueError('genuine source outcome/census fields differ')
    original_aliases=dict(out['proof_aliases']);aliases=dict(original_aliases)
    proof_dir=target/'_genuine48_proof'
    if proof_dir.is_symlink():raise ValueError('proof COPY directory cannot be a link')
    proof_dir.mkdir(parents=True,exist_ok=True)
    copied={};expected_by_logical={}
    def identity(logical):
        q=Path(logical)
        return str((source/q if not q.is_absolute() else q).resolve())
    original_keys={}
    for key in original_aliases:
        normalized=identity(key)
        if normalized in original_keys:raise ValueError('duplicate original logical proof aliases')
        original_keys[normalized]=key
    alias_keys=dict(original_keys)
    def origin(logical):
        key=original_keys.get(identity(logical))
        q=Path(original_aliases[key] if key is not None else str(logical))
        return (source/q).resolve() if not q.is_absolute() else q.resolve()
    def clone(logical,expected,exact=None):
        logical=str(logical);actual=origin(logical)
        if sha(actual)!=expected:raise ValueError('genuine original proof SHA mismatch: '+logical)
        normalized=identity(logical)
        previous=expected_by_logical.get(normalized)
        if previous is not None and previous!=expected:raise ValueError('ambiguous logical proof SHA')
        expected_by_logical[normalized]=expected
        dst=Path(exact) if exact is not None else proof_dir/expected/actual.name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.resolve().is_relative_to(target):raise ValueError('proof COPY escape')
        if dst.is_symlink():raise ValueError('proof file may not be a symlink')
        if dst.exists():
            if sha(dst)!=expected:raise ValueError('existing COPY has different proof bytes')
        else:shutil.copy2(actual,dst)
        if sha(dst)!=expected:raise ValueError('genuine copied proof SHA mismatch')
        key=alias_keys.setdefault(normalized,logical)
        aliases[key]=str(dst.resolve());copied[logical]=dict(path=str(dst.resolve()),sha256=expected)
        return dst
    def obj(ref):
        return json.loads(clone(ref['path'],ref['sha256']).read_text())
    def native(name,logical,expected):
        if Path(name).name!=name or name in ('.','..'):raise ValueError('declared native basename')
        folder=target/name
        if folder.is_symlink():folder.unlink()
        folder.mkdir(parents=True,exist_ok=True)
        dst=folder/'daily.parquet'
        if dst.is_symlink():dst.unlink()
        return clone(logical,expected,dst)
    line=out['lineage'];plan=obj(dict(path=line['recovery_plan_path'],sha256=line['recovery_plan_sha256']))
    seal=obj(plan['original']['seal'])
    mf=obj(dict(path=seal['original_MF_path'],sha256=seal['original_MF_sha256']))
    obj(dict(path=seal['old_terminal_path'],sha256=seal['old_terminal_sha256']))
    for phase in ('original','current'):
        ledger=line[phase]
        leaf='attempts48.jsonl' if phase=='original' else 'attempts48_resumed.jsonl'
        dst=target/leaf
        if dst.is_symlink():dst.unlink()
        clone(ledger['ledger_path'],ledger['ledger_sha256'],dst)
    for logical,h in mf['frozen'].items():clone(logical,h)
    for logical,v in seal['canonical_before_changes'].items():
        clone(logical,v['sha256']);clone(v['snapshot'],v['sha256'])
    for phase in ('original','current'):
        part=plan[phase]
        scientific=obj(part['source_manifest']);obj(part['input_manifest']);files=obj(part['source_files'])
        for logical,h in scientific['files'].items():clone(logical,h)
        for row in files['rows']:clone(row['source'],row['after'])
    if set(out['native_proof'])!=set(out['completed_names']):raise ValueError('only genuine completed native proofs')
    for name,p in out['native_proof'].items():native(name,p['path'],p['sha256'])
    for name,p in plan['reused_native'].items():
        native(name,p['path'],p['sha256'])
        original=seal['saved_native8'][name]
        if original['sha256']!=p['sha256']:raise ValueError('old8 original/copy SHA differs')
        native(name,original['path'],original['sha256'])
    # The six sealed old controls are immutable native evidence, not new trials.
    for name,h in mf['control_series_sha256'].items():
        logical=str(source/name/'daily.parquet')
        native(name,logical,h)
    reference=plan['reference'];name=Path(reference['path']).parent.name
    native(name,reference['path'],reference['sha256'])
    out['proof_aliases']=aliases;census['proof_aliases']=aliases
    write_json(target/'outcomes48.json',out);write_json(target/'terminal_census48.json',census)
    receipt=dict(kind='GENUINE_COPY48_METADATA_ALIASES_ONLY',original_outcome_sha256=sha(source/'outcomes48.json'),
        original_census_sha256=sha(source/'terminal_census48.json'),copied_outcome_sha256=sha(target/'outcomes48.json'),
        copied_census_sha256=sha(target/'terminal_census48.json'),copied=copied,
        no_hashed_plan_MF_source_input_rewrite=True,no_native_generation=True)
    write_json(proof_dir/'COPY_RECEIPT.json',receipt)
    return out,receipt
