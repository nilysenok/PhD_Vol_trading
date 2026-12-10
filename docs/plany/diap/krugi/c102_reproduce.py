"""C102 development screen, size1, fixed centres; no test-period access.

Run only after independent synthetic PASS. --check repeats the calculation
without changing JSON, report or append-only view files.
"""
import argparse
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
import c_dannye as D
import c_dvizhok as E
import c_ispolnenie as I
from c100_reproduce import metrics,primary,controls,HEADER,sha
from c102_lifecycle import NAMES,CENTRES,simulate
from c102_provenance import fingerprints,load_market,digest

BASE = Path(__file__).parent
RESULT = BASE/'c102_result.json'
REPORT = BASE/'c102_setka.md'
CEL = ROOT/'docs/plany/diap/cel'
OUTCOMES = BASE/'c102_attempts.jsonl'
MANIFESTS = BASE/'c102_artifacts'
DATA = ROOT/'data/run/diap_c102'


def serial(value):
    return value.item() if isinstance(value,np.generic) else str(value)


def durable_json(path,value,mode='x'):
    with Path(path).open(mode) as stream:
        stream.write(json.dumps(value,sort_keys=True,default=serial)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def record(name,attempt_id,cel=CEL,provenance_sha='synthetic',run_id='synthetic',descriptor=None):
    strategy = name[:2] if not name.startswith('control') else name[-2:]
    path = cel/f'prosmotry_c102_{strategy}.csv'
    rows = []
    if path.exists():
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            if next(reader)!=HEADER:
                raise ValueError(f'Unexpected schema {path}')
            rows = list(reader)
    description = f'C102 {name}; START; attempt_id={attempt_id}; size=1; window=2015..2021-12-30'
    description += '; parameter='+str(CENTRES.get(name,'control'))
    description += f'; run_id={run_id}; provenance_sha256={provenance_sha}'
    if descriptor is not None:
        description += '; descriptor='+json.dumps(descriptor,sort_keys=True)
    if any(row[1].startswith(f'C102 {name};') for row in rows):
        description += '; повтор просмотра'
    with path.open('a',newline='') as stream:
        writer = csv.writer(stream)
        if not rows and path.stat().st_size==0:
            writer.writerow(HEADER)
        writer.writerow([len(rows)+1,description,*['']*6])
        stream.flush()
        os.fsync(stream.fileno())


def evaluate(name,callback,market,strategy,check=False,cel=CEL,
             outcomes=OUTCOMES,manifests=MANIFESTS,data=DATA,
             provenance_sha='synthetic',run_id='synthetic',descriptor=None):
    attempt_id = uuid.uuid4().hex
    if not check:
        record(name,attempt_id,cel,provenance_sha,run_id,descriptor)
    try:
        rez = callback()
        artifacts = {}
        if not check:
            folder = data/attempt_id
            folder.mkdir(parents=True,exist_ok=False)
            for key in ('dni','sdelki','ledger'):
                if key in rez:
                    path = folder/f'{key}.parquet'
                    rez[key].to_parquet(path,index=False)
                    with path.open('rb') as stream:
                        os.fsync(stream.fileno())
                    artifacts[key] = dict(path=str(path),sha256=sha(path))
            if 'campaigns' in rez:
                durable_json(folder/'campaigns.json',rez['campaigns'])
                artifacts['campaigns'] = dict(path=str(folder/'campaigns.json'),
                    sha256=sha(folder/'campaigns.json'))
        m = metrics(market,rez,strategy)
        for key in ('position_sha256','diagnostic'):
            if key in rez:
                m[key] = rez[key]
        if not check:
            manifests.mkdir(parents=True,exist_ok=True)
            durable_json(manifests/f'{attempt_id}.json',dict(attempt_id=attempt_id,
                name=name,artifacts=artifacts,metrics=m,run_id=run_id,
                provenance_sha256=provenance_sha))
            durable_json(outcomes,dict(attempt_id=attempt_id,name=name,status='SUCCESS',
                manifest=str(manifests/f'{attempt_id}.json'),run_id=run_id,
                provenance_sha256=provenance_sha),mode='a')
        return m
    except BaseException as error:
        if not check:
            durable_json(outcomes,dict(attempt_id=attempt_id,name=name,
                status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'ERROR',
                exception=type(error).__name__,message=str(error),trace=traceback.format_exc(),
                run_id=run_id,provenance_sha256=provenance_sha),mode='a')
        raise


def diagnostic(b,run):
    """Fixed shares per campaign: K=1 cash unit, P_ref=entry open.

    cash=sum(-delta_x/P_ref * fill - c*abs(delta_x/P_ref)*fill).
    Remaining shares marked at final close. This cash book differs from
    linear log-return book; fees have price/P_ref scaling rather than c|dx|.
    FIFO assigns realized lots; total cash plus mark equals that accounting.
    Dividends excluded here only (diagnostic prices/fees, not main metrics).
    """
    ledger = run['ledger']
    references = {v['campaign']:float(b.open.iloc[v['entry_bar']]) for v in run['campaigns']}
    cash,shares,fees,realized,lots = 0.,0.,0.,0.,[]
    for row in ledger.itertuples(index=False):
        delta = row.delta_x/references[row.campaign]
        price = float(b.open.iloc[row.bar])
        fee = .0005*abs(delta)*price
        cash -= delta*price+fee
        shares += delta
        fees += fee
        if delta>0:
            lots.append([delta,price*(1+.0005)])
        else:
            remaining = -delta
            while remaining>1e-14 and lots:
                quantity = min(remaining,lots[0][0])
                realized += quantity*(price*(1-.0005)-lots[0][1])
                lots[0][0] -= quantity
                remaining -= quantity
                if lots[0][0]<1e-14:
                    lots.pop(0)
    unrealized = sum(q*(float(b.close.iloc[-1])-cost) for q,cost in lots)
    assert np.isclose(realized+unrealized,cash+shares*float(b.close.iloc[-1]),atol=1e-9)
    return dict(K=1.,P_ref='open of initial entry per campaign',
        unit='cash units, sum across campaigns; price/fees only',
        price_fee_cash_plus_terminal_mark=cash+shares*float(b.close.iloc[-1]),
        fifo_realized=realized,fifo_unrealized=unrealized,
        cash_fees=fees,contract_fees=float(ledger.fee.sum()),
        formula_difference='fixed shares cash return vs contract log return; fee scales fill/P_ref')


def central(market,name):
    positions,parts,ledgers,digests,diagnostics,campaigns = {},[],[],{},{},{}
    for ticker,b in market['bary'].items():
        run = simulate(b,name)
        pos = run['position']
        positions[ticker] = pos
        frame = I.v_dni(b,pos)
        frame.insert(0,'ticker',ticker)
        parts.append(frame)
        ledger = run['ledger'].copy()
        ledger.insert(0,'ticker',ticker)
        ledgers.append(ledger)
        digests[ticker] = hashlib.sha256(pos.astype('<f8').tobytes()).hexdigest()
        diagnostics[ticker] = diagnostic(b,run)
        campaigns[ticker] = run['campaigns']
    E._plecho(market,positions)
    codes = {t:np.zeros(len(p),np.int8) for t,p in positions.items()}
    trades = I.sdelki_iz_pozicij(market['bary'],positions,codes)
    return dict(dni=pd.concat(parts,ignore_index=True),sdelki=trades,
        ledger=pd.concat(ledgers,ignore_index=True),position_sha256=digests,
        diagnostic=diagnostics,campaigns=campaigns)


def calculate(check):
    market = load_market()
    hashes = fingerprints(market)
    operations = controls()
    hashes['control_descriptors'] = operations
    provenance_sha,run_id = digest(hashes),uuid.uuid4().hex
    if not check:
        MANIFESTS.mkdir(parents=True,exist_ok=True)
        durable_json(MANIFESTS/f'run_{run_id}.json',dict(run_id=run_id,
            provenance_sha256=provenance_sha,provenance=hashes))
    latest = max(b.vremya.max() for b in market['bary'].values())
    assert latest<=pd.Timestamp('2021-12-30 23:59:59')
    assert len(market['bumagi'])==17
    result = dict(window=['2015-01-01','2021-12-30'],last_bar=str(latest),
        provenance=hashes,controls={},centres={})
    for strategy,op in operations.items():
        m = evaluate('control_'+strategy,lambda op=op:E.poschitat(market,op),
            market,strategy,check,provenance_sha=provenance_sha,run_id=run_id,descriptor=op)
        result['controls'][strategy] = m
    for name in NAMES:
        m = evaluate(name,lambda name=name:central(market,name),market,name[:2],check,
            provenance_sha=provenance_sha,run_id=run_id)
        m['primary_screen'] = primary(m,result['controls'][name[:2]],name[:2])
        result['centres'][name] = m
        print(name,m['sharpe_ew'],m['primary_screen'],flush=True)
    current = fingerprints(market)
    current['control_descriptors'] = controls()
    assert current==hashes,'Inputs changed'
    return result


def render(result):
    lines = ['# C102 — разработка 2015–30.12.2021','',
        'Размер1, веса1/17; прогрев2014. Комиссия0,05%/сторона.',
        'Сигналы после close, исполнение следующим open.',
        'Основная книга: прежний линейный net и серии позиций.',
        'Без5%: удаляются целые серии, включая частичные доли.','',
        '| ID | Ш | без5% | мера% | допуск центра |',
        '|---|---:|---:|---:|---|']
    for name,m in result['centres'].items():
        status = 'прошёл' if m['primary_screen']['passed'] else 'отказ'
        lines.append(f"|{name}|{m['sharpe_ew']:.3f}|{m['without_best5']:.3f}|{100*m['mera']:.2f}|{status}|")
    lines += ['', 'Отказавшим центрам соседи и подбор не разрешены.',
        'Прошедший центр ещё требует полного допуска C102.',
        'Проверка2022+ не открывалась; пороги не менялись.',
        'Диагностика: K=1, P_ref=open начального входа кампании.',
        'delta_N=delta_x/P_ref; cash fee=c|delta_N|P_fill.',
        'Линейная книга: log доходы и fee=c|delta_x|.',
        'Диагностика цен/комиссий не заменяет основную цель.',
        'Её единица — денежная единица; дивиденды не включены.',
        'Правый остаток оценён рынком; выход2022 не выдуман.']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if not args.check and (RESULT.exists() or REPORT.exists()):
        raise FileExistsError('Refuse replacing existing C102 results')
    result = calculate(args.check)
    encoded = json.dumps(result,indent=2,sort_keys=True,default=serial)
    if args.check:
        assert RESULT.read_text()==encoded,'Saved results differ'
        assert REPORT.read_text()==render(result),'Report differs'
        print('PASS reproducible six centres and controls')
    else:
        RESULT.write_text(encoded)
        REPORT.write_text(render(result))


if __name__=='__main__':
    main()
