"""C103 research runner. Historical use requires parent frame+synthetic gates.

No raw-file digests: provenance hashes selected tables/schema/index and
the static local financial/research import closure. --check is read-only.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_dvizhok as E
import c_ispolnenie as I
from c100_reproduce import HEADER,sha,controls,metrics,primary
from c102_provenance import digest
from c103_inputs import load_markets,prepare,carry_legacy,cut_warmup
from c103_events import NAMES,CENTRES,generate
from c103_execution import simulate

BASE = Path(__file__).parent
RESULT,REPORT = BASE/'c103_result.json',BASE/'c103_setka.md'
CEL,MANIFESTS = ROOT/'docs/plany/diap/cel',BASE/'c103_artifacts'
OUTCOMES,DATA = BASE/'c103_attempts.jsonl',ROOT/'data/run/diap_c103'


def serial(value):
    return value.item() if isinstance(value,np.generic) else str(value)


def durable_json(path,value,mode='x'):
    with Path(path).open(mode) as stream:
        stream.write(json.dumps(value,sort_keys=True,default=serial)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def code_dependencies(seeds):
    """Local static imports plus literal lazy _mod/import_module calls."""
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
                if function in ('_mod','import_module','__import__'):
                    arg = node.args[0]
                    if isinstance(arg,ast.Constant) and isinstance(arg.value,str):
                        names = [arg.value]
            for name in names:
                for folder in (BASE,ROOT/'scripts/diap'):
                    candidate = folder/(name.split('.')[0]+'.py')
                    if candidate.exists() and candidate not in visited:
                        pending.append(candidate)
    return visited


def provenance(full,standard,sources,operations,original_standard=None):
    seeds = {Path(__file__),BASE/'c103_inputs.py',BASE/'c103_models.py',
        BASE/'c103_execution.py',BASE/'c103_events.py'}
    code = code_dependencies(seeds)|seeds|{ROOT/'docs/plany/diap/kartochki/C103.md',
        BASE/'c103_unit_actions.json',BASE/'irao_data_quality.md'}
    return dict(selected_sources={k:digest(v) for k,v in sources.items()},
        full_market=digest({k:v for k,v in full.items() if k!='klyuch'}),
        standard_market=digest({k:v for k,v in standard.items() if k!='klyuch'}),
        original_standard_market=digest(None if original_standard is None else
            {k:v for k,v in original_standard.items() if k!='klyuch'}),
        control_descriptors=operations,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(code)},
        serialization='schema/index/order/values pandas hash uint64 little-endian',
        pandas_version=pd.__version__,numpy_version=np.__version__)


def record(name,strategy,attempt_id,run_id,provenance_sha,cel=CEL):
    path = cel/f'prosmotry_c103_{strategy}.csv'
    rows = []
    if path.exists():
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            if next(reader)!=HEADER:
                raise ValueError(f'Unexpected schema {path}')
            rows = list(reader)
    description = f'C103 {name}; START; attempt_id={attempt_id}; run_id={run_id}'
    description += f'; provenance_sha256={provenance_sha}; size=1'
    description += '; parameter='+str(CENTRES.get(name,'known control'))
    if name.startswith('control_'):
        description += '; fixed_views=original-unmasked-ref,original-cut-std,normalized-cut-std,normalized-cut-fullraw-PRIMARY'
    if any(row[1].startswith(f'C103 {name};') for row in rows):
        description += '; повтор просмотра'
    with path.open('a',newline='') as stream:
        writer = csv.writer(stream)
        if not rows and path.stat().st_size==0:
            writer.writerow(HEADER)
        writer.writerow([len(rows)+1,description,*['']*6])
        stream.flush()
        os.fsync(stream.fileno())


def save_tables(rez,folder):
    artifacts = {}
    folder.mkdir(parents=True,exist_ok=False)
    for key in ('dni','sdelki','ledger','events','fits','labels','campaigns','grid_delta','diagnostics',
                'original_standard_days','normalized_standard_days','original_unmasked_days'):
        frame = rez.get(key)
        if frame is None:
            continue
        if not isinstance(frame,pd.DataFrame):
            frame = pd.DataFrame(frame)
        path = folder/f'{key}.parquet'
        frame.to_parquet(path,index=False)
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
        artifacts[key] = dict(path=str(path),sha256=sha(path),rows=len(frame))
    return artifacts


def evaluate(name,callback,market,strategy,check=False,cel=CEL,outcomes=OUTCOMES,
             manifests=MANIFESTS,data=DATA,run_id='synthetic',provenance_sha='synthetic'):
    attempt_id = uuid.uuid4().hex
    if not check:
        record(name,strategy,attempt_id,run_id,provenance_sha,cel)
    try:
        rez = callback()
        artifacts = {} if check else save_tables(rez,data/attempt_id)
        m = metrics(market,rez,strategy)
        for key in ('position_sha256','availability','legacy_metrics','normalized_standard_metrics',
                    'original_unmasked_reference','frame_summary'):
            if key in rez:
                m[key] = rez[key]
        if not check:
            manifests.mkdir(parents=True,exist_ok=True)
            path = manifests/f'{attempt_id}.json'
            durable_json(path,dict(name=name,attempt_id=attempt_id,run_id=run_id,
                provenance_sha256=provenance_sha,artifacts=artifacts,metrics=m))
            durable_json(outcomes,dict(name=name,attempt_id=attempt_id,run_id=run_id,
                provenance_sha256=provenance_sha,status='SUCCESS',manifest=str(path)),mode='a')
        return m
    except BaseException as error:
        if not check:
            durable_json(outcomes,dict(name=name,attempt_id=attempt_id,run_id=run_id,
                provenance_sha256=provenance_sha,
                status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'ERROR',
                exception=type(error).__name__,message=str(error),trace=traceback.format_exc()),mode='a')
        raise


def assemble(market,positions):
    parts = []
    for ticker,b in market['bary'].items():
        frame = I.v_dni(b,positions[ticker])
        frame.insert(0,'ticker',ticker)
        parts.append(frame)
    E._plecho(market,positions)
    codes = {t:np.zeros(len(p),np.int8) for t,p in positions.items()}
    return dict(dni=pd.concat(parts,ignore_index=True),
        sdelki=I.sdelki_iz_pozicij(market['bary'],positions,codes),
        position_sha256={t:hashlib.sha256(p.astype('<f8').tobytes()).hexdigest()
            for t,p in positions.items()})


def tagged(frame,ticker):
    frame = frame.copy()
    frame.insert(0,'ticker',ticker)
    return frame


def central(market,name,contexts):
    positions,tables,availability = {},{k:[] for k in ('events','fits','labels','ledger','campaigns','diagnostics')},{}
    for ticker,b in market['bary'].items():
        if ticker not in contexts:
            contexts[ticker] = prepare(b)
        generated = generate(b,name,context=contexts[ticker])
        run = simulate(b,generated,name)
        positions[ticker] = run['position']
        for key in tables:
            frame = generated[key] if key in generated else pd.DataFrame(run[key])
            tables[key].append(tagged(frame,ticker))
        fits = generated['fits']
        availability[ticker] = dict(raw_bars=len(b),standard_days=len(contexts[ticker]['standard']),
            complete_hours=len(contexts[ticker]['hours']),events=len(generated['events']),
            fit_reasons={} if fits.empty else fits.reason.value_counts().to_dict(),
            day_reasons=generated['diagnostics'].reason.value_counts().to_dict(),
            campaigns=len(run['campaigns']))
    rez = assemble(market,positions)
    rez.update({k:pd.concat(parts,ignore_index=True) for k,parts in tables.items()})
    rez['availability'] = availability
    return rez


def frame_summary(market,positions,days):
    days = days[(days.den>=pd.Timestamp('2015-01-01'))&(days.den<=pd.Timestamp('2021-12-30'))]
    return dict(sum_net=float(days.net.sum()/17),sum_fees=float(days.komissiya.sum()/17),
        sum_exposure=float(days.eksp.sum()/17),n_dates=int(days.den.nunique()),
        right_mark={t:dict(timestamp=str(b.vremya.iloc[-1]),close=float(b.close.iloc[-1]),
            position=float(positions[t][-1])) for t,b in market['bary'].items()})


def control(full,standard,op,strategy,original_standard=None):
    original_standard = standard if original_standard is None else original_standard
    original = E.poschitat(original_standard,op,s_poziciyami=True)
    original_unmasked = metrics(original_standard,original,strategy)
    original_unmasked_days = original['dni']
    unmasked_positions = {t:original['pozicii'].loc[original['pozicii'].ticker==t,'poz'].to_numpy()
        for t in original_standard['bary']}
    original_positions = {t:cut_warmup(unmasked_positions[t],b.vremya)
        for t,b in original_standard['bary'].items()}
    original_cut = assemble(original_standard,original_positions)
    legacy = E.poschitat(standard,op,s_poziciyami=True)
    positions = {t:cut_warmup(legacy['pozicii'].loc[legacy['pozicii'].ticker==t,'poz'].to_numpy(),b.vremya)
        for t,b in standard['bary'].items()}
    normalized_cut = assemble(standard,positions)
    lifted = {t:carry_legacy(standard['bary'][t],positions[t],b) for t,b in full['bary'].items()}
    rez = assemble(full,lifted)
    rez['legacy_metrics'] = metrics(original_standard,original_cut,strategy)
    rez['original_unmasked_reference'] = original_unmasked
    rez['normalized_standard_metrics'] = metrics(standard,normalized_cut,strategy)
    rez['original_standard_days'],rez['normalized_standard_days'] = original_cut['dni'],normalized_cut['dni']
    rez['original_unmasked_days'] = original_unmasked_days
    rez['frame_summary'] = dict(legacy=frame_summary(original_standard,original_positions,original_cut['dni']),
        original_unmasked=frame_summary(original_standard,unmasked_positions,original_unmasked_days),
        normalized_standard=frame_summary(standard,positions,normalized_cut['dni']),
        full_raw=frame_summary(full,lifted,rez['dni']))
    rez['grid_delta'] = normalized_cut['dni'].merge(rez['dni'],on=['ticker','den'],how='outer',
        suffixes=('_normalized_standard','_normalized_raw')).fillna(0)
    return rez


def calculate(check=False):
    full,standard,original_standard,sources = load_markets()
    assert len(full['bumagi'])==17
    assert max(b.vremya.max() for b in full['bary'].values())<pd.Timestamp('2021-12-31')
    operations = controls()
    inputs = provenance(full,standard,sources,operations,original_standard)
    run_id,provenance_sha = uuid.uuid4().hex,digest(inputs)
    if not check:
        MANIFESTS.mkdir(parents=True,exist_ok=True)
        durable_json(MANIFESTS/f'run_{run_id}.json',dict(run_id=run_id,
            provenance_sha256=provenance_sha,provenance=inputs))
    kwargs = dict(check=check,run_id=run_id,provenance_sha=provenance_sha)
    result = dict(window=['2015-01-01','2021-12-30'],provenance=inputs,controls={},centres={})
    for strategy,op in operations.items():
        result['controls'][strategy] = evaluate('control_'+strategy,
            lambda op=op,strategy=strategy:control(full,standard,op,strategy,original_standard),full,strategy,**kwargs)
    contexts = {}
    for name in NAMES:
        m = evaluate(name,lambda name=name:central(full,name,contexts),full,name[:2],**kwargs)
        m['primary_screen'] = primary(m,result['controls'][name[:2]],name[:2])
        result['centres'][name] = m
        print(name,m['sharpe_ew'],m['primary_screen'],flush=True)
    assert provenance(full,standard,sources,operations,original_standard)==inputs,'Inputs changed'
    return result


def control_frame_report(control):
    lines = ['', 'Контроль: год / Шref / Шстар / Шнорм / Шraw']
    for year in sorted(control['years']):
        values = [control[key]['years'][year] for key in
            ('original_unmasked_reference','legacy_metrics','normalized_standard_metrics')]
        lines.append(year+': '+' / '.join(f'{v:.3f}' for v in values+[control['years'][year]]))
    frames = [control['frame_summary'][key] for key in
        ('original_unmasked','legacy','normalized_standard','full_raw')]
    lines += ['Frame: ref / стар / норм / raw; суммы2015–2021.',
        'sum_net/fees: доли; exposure: контракт-дни.']
    for key in ('sum_net','sum_fees','sum_exposure','n_dates'):
        lines.append(key+': '+' / '.join(f'{frame[key]:.5g}' for frame in frames))
    lines += ['Правый mark: ref / стар / норм / raw; цены,x,time.']
    for ticker in sorted(frames[-1]['right_mark']):
        marks = [frame['right_mark'][ticker] for frame in frames]
        lines.append(ticker+' C: '+' / '.join(f"{m['close']:.5g}" for m in marks))
        lines.append(ticker+' x: '+' / '.join(f"{m['position']:.3f}" for m in marks))
        lines.append(ticker+' t: '+marks[0]['timestamp']+' / '+marks[-1]['timestamp'])
    return lines


def report(result):
    lines = ['# C103: только разработка2015–30.12.2021','',
        'Полный raw financial grid общий для новых и контролей.',
        'Прежние E descriptors; единицы/financial frame иные.',
        'Разница единиц/mark не названа новой премией.',
        'Кстар/Кнорм: original/normalized standard с cut2015.',
        'Кraw: normalized fullraw с cut2015, PRIMARY.',
        'Кref без5%: исходный журнал E, только reference.',
        'Кref/Кстар сохраняют исходный IRAO unit-разрыв.',
        'Cut-версии/новые: единые серии ненулевой poz.',
        'DD: п.п. накопленного контрактного net, не cash-loss.',
        'Доход/год и сделки/17/календарный год — прежние P.','']
    for strategy in ('S5','S6'):
        rows = [('Кref',result['controls'][strategy]['original_unmasked_reference']),
            ('Кстар',result['controls'][strategy]['legacy_metrics']),
            ('Кнорм',result['controls'][strategy]['normalized_standard_metrics']),
            ('Кraw',result['controls'][strategy])]
        rows += [(k,v) for k,v in result['centres'].items() if k.startswith(strategy)]
        lines += [strategy,'|ID|Ш|доход%/год|DDп.п.|приб.дни%|','|---|---:|---:|---:|---:|']
        for k,m in rows:
            lines.append(f"|{k}|{m['sharpe_ew']:.3f}|{m['dohodnost_pct']:.3f}|"
                f"{m['prosadka_pct']:.3f}|{m['dolya_pribylnyh_dnej_pct']:.3f}|")
        lines += ['', '|ID|эксп%|сделок/год|без5%Ш|мера%|','|---|---:|---:|---:|---:|']
        for k,m in rows:
            lines.append(f"|{k}|{m['ekspoziciya_pct']:.3f}|{m['sdelok_vhodov_v_god']:.3f}|"
                f"{m['without_best5']:.3f}|{100*m['mera']:.3f}|")
        for k,m in rows[4:]:
            lines.append(k+(': центр прошёл, нужен полный допуск' if m['primary_screen']['passed'] else ': отказ центра, без соседей/подбора'))
        control = result['controls'][strategy]
        lines += control_frame_report(control)
        lines.append('')
    lines += ['Обучение OLS: counterfactual gross price-hours raw.',
        'IRAO20.01.2015+: OHLC,DPS/100; volume*100.',
        'Кref: original unmasked reference, не кандидат.',
        'Cut2015: 2014-серии отброшены до их полного нуля.',
        'Выходные/часы вне входного окна входят в обучение.',
        'Это distribution shift; после просмотра не меняется.',
        'События/реальные входы только Mon–Fri11:00–17:50.',
        'Выходы/carry на любом наблюдавшемся raw баре.',
        'Без5% удаляет целые серии; комиссия на каждый dx.',
        'FIFO не используется как основная метрика.',
        'Проверка2022+ не открывалась; пороги неизменны.']
    assert max(map(len,lines))<=60
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if not args.check and (RESULT.exists() or REPORT.exists()):
        raise FileExistsError('Refuse replacing C103 output')
    result = calculate(args.check)
    encoded = json.dumps(result,sort_keys=True,indent=2,default=serial)
    if args.check:
        assert RESULT.read_text()==encoded
        assert REPORT.read_text()==report(result)
        print('PASS reproducible six centres and full/legacy controls')
    else:
        with RESULT.open('x') as stream:
            stream.write(encoded)
        with REPORT.open('x') as stream:
            stream.write(report(result))


if __name__=='__main__':
    main()
