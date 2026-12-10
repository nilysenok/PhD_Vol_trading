"""Selected-development provenance only: never hash raw parquet bytes."""
import csv
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_dannye as D
import c_indeks as IX


def load_market():
    """Use bounded base readers, avoiding zagruzit's whole-file hashes.

    Dividend parsing applies the same godna/date/ticker/dps mapping as DV;
    the selected rows, rather than the whole CSV, enter provenance.
    """
    end = D.GRANICA_RAZRABOTKI
    rows = []
    with Path(D.PUTI['dividendy']).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['godna_korr']=='1' and pd.Timestamp(row['last_cum_date'])<=end:
                rows.append(dict(ticker=str(row['ticker']),
                    last_cum=pd.Timestamp(row['last_cum_date']),dps=float(row['dps_v_cenah'])))
    dividends = pd.DataFrame(rows,columns=['ticker','last_cum','dps'])
    dividends = dividends.sort_values(['ticker','last_cum']).reset_index(drop=True)
    bars = D.chitat_bary('M10',end,D.PUTI,list(D.BUMAGI))
    index_days = D.chitat_imoex(D.PUTI['imoex'],end)
    rate = D.stavka('razrabotka')
    index_bars = IX.chitat(D.PUTI['imoex'],end)
    source_digests = {name:digest(table) for name,table in
        [('bars',bars),('index_days',index_days),('rate',rate),
         ('index_bars',index_bars),('dividends',dividends)]}
    market = D.sobrat_rynok(bars,index_days,rate,'M10','razrabotka',end,
        dividendy=dividends,indeks=index_bars)
    market['c102_selected_source_sha256'] = source_digests
    return market


def digest(value):
    """Schema/index and ordered values; pandas hash serialized little-endian."""
    h = hashlib.sha256()
    if isinstance(value,(pd.DataFrame,pd.Series,pd.Index)):
        schema = dict(type=type(value).__name__,shape=value.shape,
            dtype=str(getattr(value,'dtype','')),name=str(getattr(value,'name','')))
        if isinstance(value,pd.DataFrame):
            schema.update(columns=[str(c) for c in value.columns],
                dtypes=[str(x) for x in value.dtypes])
        if hasattr(value,'index'):
            schema.update(index_type=type(value.index).__name__,
                index_dtype=str(value.index.dtype),index_names=list(value.index.names))
        h.update(json.dumps(schema,sort_keys=True,default=str).encode())
        h.update(pd.util.hash_pandas_object(value,index=True).to_numpy(dtype='<u8').tobytes())
    elif isinstance(value,np.ndarray):
        h.update(str((value.shape,value.dtype.str)).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value,dict):
        h.update(json.dumps({str(k):digest(v) for k,v in sorted(value.items())},sort_keys=True).encode())
    else:
        h.update(json.dumps(value,sort_keys=True,default=str).encode())
    return h.hexdigest()


def fingerprints(market):
    paths = {Path(__file__),Path(__file__).with_name('c102_reproduce.py'),
        Path(__file__).with_name('c102_lifecycle.py'),
        ROOT/'docs/plany/diap/kartochki/C102.md'}
    paths |= dependencies(paths)
    code = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)}
    selected = {k:v for k,v in market.items() if k!='klyuch'}
    return dict(selected_market_sha256=digest(selected),code_sha256=code,
        serialization='schema/index + pandas hash_pandas_object ordered uint64 little-endian',
        numpy_version=np.__version__,pandas_version=pd.__version__)


def dependencies(seeds):
    """Static local import closure includes lazy financial imports before run."""
    pending = [p for p in seeds if p.suffix=='.py']
    visited = set()
    folders = [ROOT/'scripts/diap',Path(__file__).parent]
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
            for name in names:
                for folder in folders:
                    candidate = folder/(name.split('.')[0]+'.py')
                    if candidate.exists() and candidate not in visited:
                        pending.append(candidate)
    return visited
