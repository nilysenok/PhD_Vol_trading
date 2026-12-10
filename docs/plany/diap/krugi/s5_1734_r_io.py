"""FD-pinned, selected-only R input adapter. Stdlib import boundary."""
import csv
import fcntl
import io
import os
from pathlib import Path

from s5_1734_r_artifacts import digest


def identity(stat):
    return dict(dev=stat.st_dev,ino=stat.st_ino,size=stat.st_size,mtime_ns=stat.st_mtime_ns)


def verify_route(route):
    if set(route)!={'alias','target','identity'}:
        raise ValueError('Unexpected source route fields')
    alias,target = Path(route['alias']),Path(route['target'])
    if not alias.is_absolute() or not target.is_absolute() or target.resolve()!=target:
        raise ValueError('Sources require absolute canonical targets')
    if alias.resolve(strict=True)!=target or identity(target.stat())!=route['identity']:
        raise ValueError('Canonical source identity changed')
    return target


def read_consistent(route,decoder):
    """Two selected decodes from one pinned inode; never reopen its pathname."""
    target = verify_route(route)
    descriptor = os.open(target,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        fcntl.flock(descriptor,fcntl.LOCK_SH|fcntl.LOCK_NB)
        before = identity(os.fstat(descriptor))
        if before!=route['identity']:
            raise ValueError('Repoint between identity check and open')
        outputs,hashes = [],[]
        for _ in range(2):
            with os.fdopen(os.dup(descriptor),'rb') as stream:
                stream.seek(0)
                selected = decoder(stream)
                outputs.append(selected)
                hashes.append(digest(selected))
        verify_route(route)
        if identity(os.fstat(descriptor))!=before or hashes[0]!=hashes[1]:
            raise ValueError('Source changed during selected read')
        evidence = dict(route=route,fd_identity=before,selected_sha256=hashes[0],
            selected_recheck_sha256=hashes[1],decodes=2,pinned_fd=True)
        return outputs[0],evidence
    finally:
        os.close(descriptor)


def bound(end,native=None,kind='M10'):
    import pandas as pd
    value = pd.Timestamp(end)
    if pd.isna(value) or value.tzinfo is not None or value!=value.normalize():
        raise ValueError('Expected naive Moscow day boundary')
    if value>pd.Timestamp('2021-12-30'):
        raise PermissionError('R_ONLY rejects future dates before file-open')
    if native is not None:
        p = dict(native.D.PUTI)
        real = native.D._nastoyashchie(p,[kind])
        if not real:
            raise PermissionError('Native source classification must remain genuine')
        native.D._granica_chteniya(value,real)
    return value,value+pd.Timedelta(days=1)


def read_prices(route,ticker,end,native):
    import pandas as pd
    import pyarrow.parquet as pq
    last,upper = bound(end,native)
    def decode(stream):
        columns = ['timestamp','open','high','low','close','volume']
        b = pq.read_table(stream,columns=columns,filters=[('timestamp','<',upper)]).to_pandas()
        b = b.rename(columns={'timestamp':'vremya'})
        b.insert(0,'ticker',ticker)
        b = native.D._chasy(b[native.D.BAZA])
        native.D._proverit(b,last)
        if b.empty:
            raise ValueError(f'No R bars for {ticker}')
        return b
    result,evidence = read_consistent(route,decode)
    evidence['predicate'] = dict(column='timestamp',operator='<',value=str(upper))
    return result,evidence


def read_index(route,end,native):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    last,upper = bound(end,native,'imoex')
    def decode(stream):
        datatype = pq.ParquetFile(stream).schema_arrow.field('begin').type
        stream.seek(0)
        limit = upper.strftime('%Y-%m-%d') if pa.types.is_string(datatype) else upper
        b = pq.read_table(stream,columns=['begin','close'],filters=[('begin','<',limit)]).to_pandas()
        b['vremya'] = pd.to_datetime(b['begin'])
        b = native.D._chasy(b).sort_values('vremya',kind='mergesort')
        native.D._proverit(b,last)
        if b.vremya.duplicated().any():
            raise ValueError('Duplicate intraday index timestamp')
        intraday = pd.Series(b.close.to_numpy('float64'),index=pd.DatetimeIndex(b.vremya),name='close')
        intraday.index.name = 'begin'
        days = b.groupby(b.vremya.dt.normalize()).close.last().astype('float64')
        days.index.name = 'den'
        return dict(days=days,intraday=intraday)
    return read_consistent(route,decode)


def read_dividends(route,end):
    import pandas as pd
    last,_ = bound(end)
    def decode(stream):
        rows = []
        text = io.TextIOWrapper(stream,encoding='utf-8',newline='')
        reader = csv.DictReader(text)
        required = {'ticker','last_cum_date','dps_v_cenah','godna_korr'}
        if not required<=set(reader.fieldnames or []):
            raise ValueError('Dividend schema mismatch')
        for row in reader:
            flag = float(row['godna_korr']) if row['godna_korr'].strip() else float('nan')
            if flag!=1:
                continue
            date = pd.Timestamp(row['last_cum_date'])
            if date<=last:
                rows.append(dict(ticker=str(row['ticker']),last_cum=date,dps=float(row['dps_v_cenah'])))
        return pd.DataFrame(rows,columns=['ticker','last_cum','dps']).astype(
            {'ticker':str,'last_cum':'datetime64[ns]','dps':'float64'}).sort_values(
                ['ticker','last_cum']).reset_index(drop=True)
    return read_consistent(route,decode)


def read_rate(cbr_route,steps_route,end,native):
    import pandas as pd
    import pyarrow.parquet as pq
    last,_ = bound(end)
    def cbr(stream):
        cutoff = min(last,pd.Timestamp('2017-12-17'))
        b = pq.read_table(stream,columns=['date','value'],filters=[('date','<=',cutoff)]).to_pandas().sort_values('date')
        v = b.value.astype('float64')/100.
        return pd.Series(v.to_numpy(),index=pd.DatetimeIndex(b.date))[v.ne(v.shift()).to_numpy()]
    def steps(stream):
        lines = (r for r in io.TextIOWrapper(stream,encoding='utf-8') if r.strip() and not r.lstrip().startswith('#'))
        dates,values = [],[]
        for row in csv.DictReader(lines):
            date = pd.Timestamp(row['data_vstupleniya'])
            if date<=last:
                dates.append(date)
                values.append(float(row['stavka_pct'])/100.)
        return pd.Series(values,index=pd.DatetimeIndex(dates),dtype='float64').sort_index()
    a,ea = read_consistent(cbr_route,cbr)
    b,eb = read_consistent(steps_route,steps)
    combined = pd.concat([a,b]).sort_index()
    if combined.empty:
        raise ValueError('No rate coverage')
    rate = native.D._v_kalendar(combined,combined.index[0],last)
    return rate,dict(cbr=ea,steps=eb,selected_rate_sha256=digest(rate))


def load_market(config,native):
    import pandas as pd
    if config['stage']!='R_ONLY' or config['end']!='2021-12-30' or config['permitted_rezhim']!='razrabotka':
        raise PermissionError('Only fixed R mode is accepted')
    tickers = config['tickers']
    if tickers!=list(native.D.BUMAGI) or config['tf']!='M10':
        raise ValueError('Fixed17 M10 panel changed')
    routes = config['routes']
    expected = {*(f'M10_{t}' for t in tickers),'imoex','stavka','stavka_cbr','dividendy','goals'}
    if set(routes)!=expected:
        raise ValueError('Missing or extra explicit input route')
    validate_genuine_paths(config,native)
    proof,parts = {},[]
    for ticker in tickers:
        table,evidence = read_prices(routes[f'M10_{ticker}'],ticker,config['end'],native)
        columns = ['ticker','vremya','open','high','low','close','volume']
        if not isinstance(table,pd.DataFrame) or list(table.columns)!=columns or table.empty:
            raise ValueError('Explicit per-ticker price table missing or malformed')
        if set(table.ticker)!={ticker}:
            raise ValueError('Per-file ticker identity changed')
        parts.append(table)
        proof[f'M10_{ticker}'] = evidence
    index,proof['imoex'] = read_index(routes['imoex'],config['end'],native)
    dividends,proof['dividendy'] = read_dividends(routes['dividendy'],config['end'])
    rate,proof['rate'] = read_rate(routes['stavka_cbr'],routes['stavka'],config['end'],native)
    if not isinstance(dividends,pd.DataFrame) or list(dividends.columns)!=['ticker','last_cum','dps']:
        raise ValueError('Explicit exact dividend table is mandatory; None is forbidden')
    if not isinstance(index,dict) or set(index)!={'days','intraday'}:
        raise ValueError('Explicit daily and intraday index are mandatory')
    if any(not isinstance(index[k],pd.Series) for k in ('days','intraday')) or not isinstance(rate,pd.Series):
        raise ValueError('Index/rate None or invalid input type is forbidden')
    goals,proof['goals'] = read_consistent(routes['goals'],lambda f:f.read())
    import hashlib
    if hashlib.sha256(goals).hexdigest()!=config['goal_sha256']:
        raise ValueError('Goal CSV bytes changed')
    bars = pd.concat(parts,ignore_index=True)
    selected = dict(bars=bars,index_days=index['days'],index_bars=index['intraday'],
        dividends=dividends,rate=rate)
    hashes = {k:digest(v) for k,v in selected.items()}
    market = native.D.sobrat_rynok(bars,index['days'],rate,'M10','razrabotka',
        config['end'],hashi=hashes,dividendy=dividends,indeks=index['intraday'])
    return market,dict(inputs=proof,selected_sha256=hashes,market_sha256=digest(market))


def validate_genuine_paths(config,native):
    from s5_1734_r_artifacts import sha_file
    runtime = Path(config['out'])/'runtime'
    if native.D.ROOT.resolve()!=runtime.resolve() or (runtime/'docs/plany/diap/cel').exists():
        raise PermissionError('R runtime/CEL isolation changed')
    for ticker in config['tickers']:
        alias = Path(native.D.PUTI['M10'])/f'{ticker}.parquet'
        route = config['routes'][f'M10_{ticker}']
        if alias!=Path(route['alias']):
            raise ValueError('Native M10 alias path changed')
        verify_route(route)
    for key in ('imoex','stavka','stavka_cbr','dividendy'):
        route = config['routes'][key]
        if Path(native.D.PUTI[key])!=Path(route['alias']):
            raise ValueError('Native source path changed')
        verify_route(route)
    goal = Path(native.P.F_CELI)
    if goal!=runtime/'docs/plany/diap/celi_chestnyj.csv' or goal.is_symlink():
        raise ValueError('Native goals must be the exact physical runtime copy')
    if sha_file(goal)!=config['goal_sha256']:
        raise ValueError('Native runtime goal-copy bytes changed')
    if not native.D._nastoyashchie(dict(native.D.PUTI),['M10','imoex']):
        raise PermissionError('Native genuine-path classification changed')
