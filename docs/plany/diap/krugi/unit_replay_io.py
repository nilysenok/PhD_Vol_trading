"""Bounded STANDARD input factory and durable replay evidence."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/diap'))
from c102_provenance import digest,dependencies
from unit_replay_contract import sha,closure,MODULES

HEADER = ['n','opisanie_ili_pravilo','R_sharpe_ew','R1_sharpe_ew','R2_sharpe_ew',
    'R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct']


def load_market():
    """No fullraw trading view or whole raw-file hash; bounded parquet reads."""
    import pyarrow.parquet as pq
    import c_dannye as D
    import c_indeks as IX
    from c103_units import adjust_bars,adjust_dividends,load_actions
    end = pd.Timestamp('2021-12-30')
    parts = []
    for ticker in D.BUMAGI:
        b = pq.read_table(D.PUTI['M10']/f'{ticker}.parquet',
            columns=['timestamp','open','high','low','close','volume'],
            filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
                ('timestamp','<',end+pd.Timedelta(days=1))]).to_pandas()
        b = b.rename(columns={'timestamp':'vremya'})
        b['ticker'] = ticker
        parts.append(b[['ticker','vremya','open','high','low','close','volume']])
    raw = pd.concat(parts,ignore_index=True).sort_values(['ticker','vremya']).reset_index(drop=True)
    actions = load_actions()
    normalized = pd.concat([adjust_bars(b,t,actions) for t,b in raw.groupby('ticker',sort=True)],
        ignore_index=True)
    dividends = load_dividends(D.PUTI['dividendy'],end)
    normalized_dividends = adjust_dividends(dividends,actions)
    index_days,index_bars = D.chitat_imoex(D.PUTI['imoex'],end),IX.chitat(D.PUTI['imoex'],end)
    rate = D.stavka('razrabotka')
    rate = rate[rate.index>=raw.vremya.min().normalize()]
    market = D.sobrat_rynok(normalized,index_days,rate,'M10','razrabotka',end,
        dividendy=normalized_dividends,indeks=index_bars)
    sources = dict(raw_selected=raw,normalized_selected=normalized,dividends=dividends,
        normalized_dividends=normalized_dividends,index_days=index_days,
        index_bars=index_bars,rate=rate,actions=actions)
    source_sha = {k:digest(v) for k,v in sources.items()}
    source_sha['normalized_standard_market'] = digest({k:v for k,v in market.items() if k!='klyuch'})
    return market,source_sha


def load_dividends(path,end):
    rows = []
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['godna_korr']=='1' and pd.Timestamp(row['last_cum_date'])<=end:
                rows.append(dict(ticker=str(row['ticker']),
                    last_cum=pd.Timestamp(row['last_cum_date']),dps=float(row['dps_v_cenah'])))
    return pd.DataFrame(rows,columns=['ticker','last_cum','dps']).sort_values(
        ['ticker','last_cum']).reset_index(drop=True)


def serial(value):
    return value.item() if isinstance(value,np.generic) else str(value)


def durable_json(path,value,mode='x'):
    with Path(path).open(mode) as stream:
        stream.write(json.dumps(value,ensure_ascii=False,sort_keys=True,default=serial)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def record(name,strategy,attempt_id,run_id,provenance_sha,cel):
    path = Path(cel)/f'prosmotry_unit_replay_C100_102_{strategy}.csv'
    rows = []
    if path.exists():
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            if next(reader)!=HEADER:
                raise ValueError(f'Unexpected ledger schema: {path}')
            rows = list(reader)
    description = f'{name}; NORMALIZED_REAL2015_STANDARD; START; fixed-rule replay'
    description += f'; attempt_id={attempt_id}; run_id={run_id}; provenance_sha256={provenance_sha}'
    if any(row[1].startswith(name+';') for row in rows):
        description += '; повтор просмотра'
    with path.open('a',newline='') as stream:
        writer = csv.writer(stream)
        if not rows:
            writer.writerow(HEADER)
        writer.writerow([len(rows)+1,description,*['']*6])
        stream.flush()
        os.fsync(stream.fileno())


def code_fingerprints():
    base = Path(__file__).parent
    seeds = set(base/name for name in ('unit_replay_reproduce.py','unit_replay_adapter.py',
        'unit_replay_contract.py','unit_replay_io.py'))
    seeds |= {base/f'{module}.py' for module in MODULES.values()}
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(closure(seeds))}


def save_result(folder,result):
    """Never overwrite old output; preserve per-ticker signal, ledger and children."""
    for key in ('dni','sdelki','events'):
        if key in result:
            result[key].to_parquet(folder/f'{key}.parquet',index=False)
    for ticker,path in result.get('paths',{}).items():
        target = folder/ticker
        target.mkdir()
        path['ledger'].to_parquet(target/'ledger.parquet',index=False)
        durable_json(target/'campaigns.json',path['campaigns'])
        if path['signal'] is not None:
            np.save(target/'signal.npy',path['signal'],allow_pickle=False)
    for n,positions in enumerate(result.get('component_positions',[])):
        target = folder/f'component_{n:02d}'
        target.mkdir()
        for ticker,position in positions.items():
            np.save(target/f'{ticker}.npy',position,allow_pickle=False)
    durable_json(folder/'service.json',result.get('service',{}))
    files = sorted(p for p in folder.rglob('*') if p.is_file())
    for path in files:
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    return {str(p.relative_to(folder)):sha(p) for p in files}


def evaluate(name,callback,market,strategy,out,cel,outcomes,run_id,provenance_sha):
    """One counted top-level call. START precedes callback, including on failure."""
    from c100_reproduce import metrics
    attempt_id = uuid.uuid4().hex
    folder = Path(out)/name.replace(':','_')
    folder.mkdir(parents=False,exist_ok=False)
    record(name,strategy,attempt_id,run_id,provenance_sha,cel)
    start = dict(event='START',name=name,strategy=strategy,attempt_id=attempt_id,
        run_id=run_id,provenance_sha256=provenance_sha)
    durable_json(outcomes,start,'a')
    try:
        result = callback()
        artifacts = save_result(folder,result)
        values = metrics(market,result,strategy)
        values['position_sha256'] = digest(result['positions'])
        values['right_mark'] = {ticker:dict(timestamp=str(market['bary'][ticker].vremya.iloc[-1]),
            lastclose=float(market['bary'][ticker].close.iloc[-1]),position=float(p[-1]))
            for ticker,p in result['positions'].items()}
        manifest = dict(start,metrics=values,artifacts=artifacts,event='SUCCESS')
        durable_json(folder/'manifest.json',manifest)
        durable_json(outcomes,dict(start,event='SUCCESS',manifest=str(folder/'manifest.json')),'a')
        return values
    except BaseException as error:
        status = 'INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR'
        durable_json(outcomes,dict(start,event=status,error=repr(error)),'a')
        raise
