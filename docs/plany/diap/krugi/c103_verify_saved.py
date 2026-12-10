"""Read-only C103 artifact CHECK: no E/events/models and no new attempts.

It reloads bounded selected inputs solely for hashes and trace timestamps,
never rebuilding raw-price PnL, signals, labels or model fits. Numerical
metrics/W5 are checked from persisted daily/trade/ranking books only.
Control positions use declared sealed peer arrays. AUX cut W5 uses sealed
independent scalar evidence; neither side persisted AUX rank journals.
Reference child-trade W5 remains a historical scalar, not independently
matched to whole-series W5. The original run omitted a separate goals-CSV
hash: we check declared card goals and its implementation-commit bytes.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_pokazateli as P
import c_stress as ST
from c102_provenance import digest
from c103_inputs import load_markets

NAMES = ('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')
WINDOW = (pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
MAIN = tuple(P.KLYUCHI)
NUMERIC = MAIN+('R1','R2','mera','years','deviations')
FORBIDDEN = ('c_dvizhok','c103_events','c103_models','c103_execution')
OWN_SEAL = 'd9491a2ec1e7648207430e3ea6be0b085ab54809af9de1d4c7e3488fc48e4210'
BOOK_SEALS = {'result.json':'75956e43b1529bc83690a69e2adcf76342ab45543ea4f9f628d38514c9cd4cfc',
    'artifact_manifest.json':'6d044d68cb33f60958db2a4c27ed5d3598d1fbf1e96d21db4610c9be648dba99'}
TRACE_SEALS = {'trace_result.json':'06f953da1da338564512b85b4fa152b15cbab952c508c4f9fc41e58952b57777',
    'trace_artifact_manifest.json':'07d24de65cb0918eaf06a2af46d995d59e3683545574f7782197fc016b892f37'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def same(actual,expected,label):
    if isinstance(expected,dict):
        assert set(actual)==set(expected),(label,'different keys')
        for key in expected:
            same(actual[key],expected[key],label+'/'+str(key))
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        assert np.isclose(actual,expected,rtol=0,atol=1e-10,equal_nan=True),(label,actual,expected)
    else:
        assert actual==expected,(label,actual,expected)


def closure(seeds):
    pending,visited = list(seeds),set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node,ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node,ast.Call) and node.args:
                function = node.func.id if isinstance(node.func,ast.Name) else getattr(node.func,'attr','')
                arg = node.args[0]
                if function in ('_mod','import_module','__import__') and isinstance(arg,ast.Constant) and isinstance(arg.value,str):
                    names = [arg.value]
            for name in names:
                for folder in (BASE,ROOT/'scripts/diap'):
                    candidate = folder/(name.split('.')[0]+'.py')
                    if candidate.exists() and candidate not in visited:
                        pending.append(candidate)
    return visited


def code_and_goals(provenance):
    seeds = {BASE/name for name in ('c103_reproduce.py','c103_inputs.py',
        'c103_models.py','c103_events.py','c103_execution.py')}
    files = closure(seeds)|{BASE/'c103_unit_actions.json',BASE/'irao_data_quality.md',
        ROOT/'docs/plany/diap/kartochki/C103.md'}
    expected = {str(path.relative_to(ROOT)):sha(path) for path in files}
    same(expected,provenance['code_sha256'],'code/closure')
    goal_path = P.F_CELI
    historical = subprocess.check_output(['git','show',
        '883865d00:'+str(goal_path.relative_to(ROOT))],cwd=ROOT)
    assert historical==goal_path.read_bytes(),'Goals CSV differs from implementation commit'
    values = P.celi()
    for strategy,goals in {'S5':(1.28,1.8,-1.9,57.8),'S6':(2.06,3.7,-4.7,61.4)}.items():
        for key,target in zip(('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct'),goals):
            same(values[strategy][key],target,'declared goals/'+strategy+'/'+key)
    return len(expected),sha(goal_path)


def selected_inputs(provenance):
    full,standard,original,sources = load_markets()
    for key,market in [('full_market',full),('standard_market',standard),('original_standard_market',original)]:
        assert digest({k:v for k,v in market.items() if k!='klyuch'})==provenance[key],key
    same({k:digest(v) for k,v in sources.items()},provenance['selected_sources'],'selected inputs')
    assert pd.__version__==provenance['pandas_version']
    assert np.__version__==provenance['numpy_version']
    assert max(b.vremya.max() for b in full['bary'].values())<pd.Timestamp('2021-12-31')
    return full,standard,original


def attempts(result):
    outcomes = [json.loads(line) for line in (BASE/'c103_attempts.jsonl').read_text().splitlines()]
    expected = {'control_S5','control_S6',*NAMES}
    assert len(outcomes)==8 and {r['name'] for r in outcomes}==expected
    assert all(r['status']=='SUCCESS' for r in outcomes)
    assert len({r['attempt_id'] for r in outcomes})==8
    run_ids = {r['run_id'] for r in outcomes}
    assert len(run_ids)==1
    run_id = next(iter(run_ids))
    run = read_json(BASE/'c103_artifacts'/f'run_{run_id}.json')
    same(run['provenance'],result['provenance'],'run provenance')
    assert digest(run['provenance'])==run['provenance_sha256']
    starts = []
    for strategy in ('S5','S6'):
        path = ROOT/'docs/plany/diap/cel'/f'prosmotry_c103_{strategy}.csv'
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows)==4 and [int(r['n']) for r in rows]==list(range(1,5))
        starts += [r['opisanie_ili_pravilo'] for r in rows]
    for outcome in outcomes:
        matching = [s for s in starts if f"attempt_id={outcome['attempt_id']};" in s]
        assert len(matching)==1 and matching[0].startswith(f"C103 {outcome['name']}; START;")
        assert f'run_id={run_id};' in matching[0]
        assert 'provenance_sha256='+run['provenance_sha256'] in matching[0]
        assert outcome['provenance_sha256']==run['provenance_sha256']
    return outcomes


def author_artifacts(outcomes,result):
    frames,manifests,total = {},{},0
    for outcome in outcomes:
        path = Path(outcome['manifest'])
        assert path.parent.resolve()==(BASE/'c103_artifacts').resolve()
        manifest = read_json(path)
        for key in ('name','attempt_id','run_id','provenance_sha256'):
            same(manifest[key],outcome[key],'outcome '+key)
        control = outcome['name'].startswith('control_')
        expected = {'dni','sdelki','grid_delta','original_standard_days',
            'normalized_standard_days','original_unmasked_days'} if control else {
            'dni','sdelki','ledger','events','fits','labels','campaigns','diagnostics'}
        assert set(manifest['artifacts'])==expected
        tables = {}
        for key,artifact in manifest['artifacts'].items():
            location = Path(artifact['path']).resolve()
            assert location.is_relative_to((ROOT/'data/run/diap_c103').resolve())
            assert location.parent.name==outcome['attempt_id']
            assert sha(location)==artifact['sha256'],str(location)
            tables[key] = pd.read_parquet(location)
            assert len(tables[key])==artifact['rows']
            total += 1
        name = outcome['name']
        saved = result['controls'][name[-2:]] if control else result['centres'][name]
        same(manifest['metrics'],{k:v for k,v in saved.items() if k!='primary_screen'},name+'/manifest metrics')
        frames[name],manifests[name] = tables,manifest
    assert total==60
    return frames,manifests,total


def peer_files(folder):
    assert sha(folder/'own_calculation_manifest.json')==OWN_SEAL
    manifest = read_json(folder/'own_calculation_manifest.json')
    for name,expected in manifest.items():
        path = (folder/name).resolve()
        assert path.is_relative_to(folder.resolve()),name
        assert sha(path)==expected,str(path)
    return read_json(folder/'controls.json'),len(manifest)


def book_trace_evidence(folder,book,result,market):
    for path,seals in ((folder,TRACE_SEALS),(book,BOOK_SEALS)):
        for name,expected in seals.items():
            assert sha(path/name)==expected,str(path/name)
    manifest = read_json(book/'artifact_manifest.json')
    expected = {f'{name}_{ticker}_bar_book.parquet' for name in NAMES for ticker in market['bumagi']}
    expected |= {f'{name}_{suffix}' for name in NAMES for suffix in
        ('series_ranking.parquet','without_best5_days.parquet','days.parquet','metrics.json')}
    expected |= {'result.json','identical_input.json','RUN_START.json','outcomes.jsonl','c103_book_journals.py'}
    assert set(manifest)==expected and len(expected)==131
    for name,value in manifest.items():
        assert sha(book/name)==value,str(book/name)
    trace_manifest = read_json(folder/'trace_artifact_manifest.json')
    for name,value in trace_manifest.items():
        assert sha(folder/name)==value,str(folder/name)
    summary = read_json(book/'result.json')
    assert summary['status']=='PASS' and set(summary['centres'])==set(NAMES)
    for name in NAMES:
        saved,observed = result['centres'][name],summary['centres'][name]
        for key in MAIN:
            same(observed['main'][key],saved[key],name+'/BOOK/'+key)
        for key in ('without_best5','removed_best5'):
            same(observed[key],saved[key],name+'/BOOK/'+key)
        ranking = pd.read_parquet(book/f'{name}_series_ranking.parquet')
        assert int(ranking.removed.sum())==saved['removed_best5']
        days = pd.read_parquet(book/f'{name}_without_best5_days.parquet')
        same(P.pokazateli(days,market['stavka'],WINDOW,market['bumagi'])['sharpe_ew'],
            saved['without_best5'],name+'/BOOK/reduced days')
    records = [json.loads(line) for line in (book/'outcomes.jsonl').read_text().splitlines()]
    assert len(records)==12
    for name in NAMES:
        assert [r['status'] for r in records if r['name']==name]==['START','SUCCESS']
    for relative,value in read_json(book/'accounting_addendum.json')['csv'].items():
        path = ROOT/relative
        assert sha(path)==value
        with path.open(newline='') as stream:
            assert len(list(csv.DictReader(stream)))==3
    trace = read_json(folder/'trace_result.json')
    assert trace['status']=='PASS' and set(NAMES).issubset(trace['results'])
    return len(manifest),len(trace_manifest)


def measure(days,trades,market,strategy):
    metrics = P.pokazateli(days,market['stavka'],WINDOW,market['bumagi'])
    portfolio = P.ryad_portfelya(days,market['stavka'],WINDOW,market['bumagi'])
    metrics['years'] = {str(year):P.srez_goda(portfolio,pd.Timestamp(year,1,1),
        min(pd.Timestamp(year,12,31),WINDOW[1]))['sharpe_ew'] for year in range(2015,2022)}
    for key,window in [('R1',(WINDOW[0],pd.Timestamp('2018-12-31'))),
                       ('R2',(pd.Timestamp('2019-01-01'),WINDOW[1]))]:
        metrics[key] = P.pokazateli(days,market['stavka'],window,market['bumagi'])['sharpe_ew']
    metrics['mera'],metrics['deviations'] = P.mera(strategy,metrics),P.otstavaniya(strategy,metrics)
    if trades is not None:
        reduced,count = ST.bez_luchshih_sdelok(days,trades,WINDOW,.05)
        metrics['without_best5'] = P.pokazateli(reduced,market['stavka'],WINDOW,market['bumagi'])['sharpe_ew']
        metrics['removed_best5'] = int(count)
    return metrics


def compare_metrics(actual,expected,label,with_w5=True):
    for key in NUMERIC+(('without_best5','removed_best5') if with_w5 else ()):
        same(actual[key],expected[key],label+'/'+key)


def ledger_position(b,ledger):
    delta = np.zeros(len(b))
    if ledger.empty:
        return delta
    bars = ledger.bar.to_numpy(int)
    assert np.array_equal(bars,ledger.bar.to_numpy()),'Noninteger ledger bar'
    assert len(np.unique(bars))==len(bars) and np.all(np.diff(bars)>0)
    assert bars.min()>=0 and bars.max()<len(b)
    delta[bars] = ledger.delta_x.to_numpy(float)
    positions = np.cumsum(delta)
    assert np.isin(positions,[0.,1.]).all()
    same(ledger.x.to_numpy().tolist(),positions[bars].tolist(),'ledger x')
    assert np.array_equal(ledger.old_x.to_numpy(),np.r_[0.,positions[:-1]][bars])
    assert np.allclose(ledger.fee,.0005*abs(ledger.delta_x),rtol=0,atol=1e-15)
    assert np.array_equal(pd.to_datetime(ledger.timestamp).to_numpy(),b.vremya.iloc[bars].to_numpy())
    non_timer = ledger.reason!='timer'
    assert np.array_equal(ledger.loc[non_timer,'signal_bar'].to_numpy(),bars[non_timer]-1)
    entries = ledger[ledger.delta_x>0]
    times = pd.to_datetime(entries.timestamp)
    assert (times>=WINDOW[0]).all() and (times.dt.weekday<5).all()
    for entry in entries.itertuples():
        signal = b.iloc[int(entry.signal_bar)]
        assert 660<=signal.minute<=1070 and signal.den==b.den.iloc[int(entry.bar)]
        assert signal.vplus>0 and not bool(b.zapret_div.iloc[int(entry.bar)])
    assert (positions[b.vremya<WINDOW[0]]==0).all()
    return positions


def fit_metadata(name,tables,market):
    fits = tables['fits']
    if fits.empty:
        return 0
    for ticker,part in fits.groupby('ticker'):
        b = market['bary'][ticker]
        bars = part.signal_bar.to_numpy(int)
        assert np.array_equal(pd.to_datetime(part.fit_time).to_numpy(),b.decision_time.iloc[bars].to_numpy())
        valid = part[part.reason=='valid']
        if name=='S5-2':
            assert valid.n.between(30,60).all()
            assert valid.p_hat.between(0,1).all()
            assert (valid.label_end_max<valid.fit_time).all()
        elif name in ('S6-1','S6-3'):
            rank = 3 if name=='S6-1' else 4
            assert valid.n.between(120,252).all() and (valid['rank']==rank).all()
            assert (valid.label_end_max<valid.fit_time-pd.Timedelta(hours=1)).all()
            for coefficient in valid.coef:
                assert len(coefficient)==rank and np.isfinite(coefficient).all()
            assert all(value is None for value in part.loc[part.reason!='valid','coef'])
    return len(fits)


def main_book(name,tables,saved,market,peer):
    positions = {}
    control = name.startswith('control_')
    for ticker,b in market['bary'].items():
        path = peer/f'{name}_{ticker}_position.npy'
        independently_saved = np.load(path,allow_pickle=False)
        assert independently_saved.dtype==np.dtype('float64') and len(independently_saved)==len(b)
        positions[ticker] = independently_saved if control else ledger_position(b,
            tables['ledger'][tables['ledger'].ticker==ticker])
        assert np.array_equal(positions[ticker],independently_saved),(name,ticker,'position peer mismatch')
        assert hashlib.sha256(positions[ticker].astype('<f8').tobytes()).hexdigest()==saved['position_sha256'][ticker]
    peer_path = peer/(name+'_primary_days.parquet' if control else name+'_days.parquet')
    independent_days = pd.read_parquet(peer_path)
    assert set(independent_days)==set(tables['dni'])
    actual = tables['dni'].sort_values(['ticker','den']).reset_index(drop=True)
    expected = independent_days[actual.columns].sort_values(['ticker','den']).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=0,atol=1e-10)
    metrics = measure(tables['dni'],tables['sdelki'],market,name[-2:] if control else name[:2])
    compare_metrics(metrics,saved,name)
    return fit_metadata(name,tables,market) if not control else 0


def auxiliary(name,tables,saved,standard,original,peer_controls):
    strategy = name[-2:]
    for key,artifact,market,peer_key in [
        ('original_unmasked_reference','original_unmasked_days',original,'original_reference'),
        ('legacy_metrics','original_standard_days',original,'original_cut'),
        ('normalized_standard_metrics','normalized_standard_days',standard,'normalized_cut')]:
        actual = measure(tables[artifact],None,market,strategy)
        compare_metrics(actual,saved[key],name+'/'+key,with_w5=False)
        compare_metrics(peer_controls[strategy][peer_key],saved[key],name+'/peer/'+key,
            with_w5=key!='original_unmasked_reference')
    compare_metrics(peer_controls[strategy]['primary'],saved,name+'/peer/primary')


def primary_gates(result):
    for name,m in result['centres'].items():
        control = result['controls'][name[:2]]
        conditions = {'sharpe>=1.5':m['sharpe_ew']>=1.5,
            'all_years>0':all(np.isfinite(v) and v>0 for v in m['years'].values()),
            'measure<=control':m['mera']<=control['mera'],
            'drawdown>=control':m['prosadka_pct']>=control['prosadka_pct'],
            'without_best5':m['without_best5']>=(.7 if name.startswith('S5') else 1.)}
        same(conditions,m['primary_screen']['conditions'],name+'/gates')
        assert bool(m['primary_screen']['passed'])==all(conditions.values())
    assert len(result['centres'])==6 and set(result['centres'])==set(NAMES)
    assert max(map(len,(BASE/'c103_setka.md').read_text().splitlines()))<=60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true',required=True)
    parser.add_argument('--independent',type=Path,default=ROOT/'data/run/diap_c103_independent_01')
    parser.add_argument('--book',type=Path,default=ROOT/'data/run/diap_c103_book_journals_01')
    args = parser.parse_args()
    result = read_json(BASE/'c103_result.json')
    codes,goals_sha = code_and_goals(result['provenance'])
    outcomes = attempts(result)
    frames,manifests,artifacts = author_artifacts(outcomes,result)
    controls,peer_count = peer_files(args.independent)
    full,standard,original = selected_inputs(result['provenance'])
    fits = 0
    for outcome in outcomes:
        name = outcome['name']
        saved = manifests[name]['metrics']
        fits += main_book(name,frames[name],saved,full,args.independent)
        if name.startswith('control_'):
            auxiliary(name,frames[name],saved,standard,original,controls)
        else:
            compare_metrics(read_json(args.independent/f'{name}_metrics.json'),saved,name+'/peer')
    primary_gates(result)
    book_count,trace_count = book_trace_evidence(args.independent,args.book,result,full)
    assert not any(name in sys.modules for name in FORBIDDEN),'Forbidden strategy module imported'
    print(f'PASS 8 START/8 SUCCESS; {artifacts} author SHA; {peer_count} peer SHA; {codes} source SHA')
    print(f'PASS bounded selected hashes; main book/metrics/W5; AUX metrics; {fits} fit metadata rows; six gates')
    print(f'PASS {book_count} BOOK and {trace_count} trace SHA; six BOOK journals/counts/reduced-day W5')
    print('BOOK supplement: previously authorized financial-only repeat, not rerun by this verifier')
    print('SCOPE control positions: declared sealed peer arrays; author retained SHA only')
    print('SCOPE AUX cut W5: independent scalar/source evidence, no persisted rank journal')
    print('SCOPE reference child W5: historical scalar, not matched to whole-series W5')
    print('SCOPE goals CSV absent from original run SHA; declared goals and git883865d00 checked; SHA='+goals_sha)
    print('READ ONLY: no E/events/models/raw-PnL replay; no new attempts or output restoration')


if __name__=='__main__':
    main()
