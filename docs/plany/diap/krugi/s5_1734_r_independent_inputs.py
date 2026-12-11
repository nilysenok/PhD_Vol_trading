"""One independent bounded input pass; no native trading or money calls."""
import hashlib
import os
from pathlib import Path

from s5_1734_r_artifacts import digest,durable_json,sha_file
import s5_1734_r_io as IO
from s5_1734_r_independent_contract import parse_goals


def selected_schema(value):
    import pandas as pd
    if not isinstance(value,(pd.DataFrame,pd.Series)):
        raise TypeError('Selected inputs must be typed pandas tables/Series')
    result=dict(type=type(value).__name__,shape=list(value.shape),index_dtype=str(value.index.dtype),
        index_names=list(value.index.names))
    if isinstance(value,pd.Series):
        result.update(name=value.name,dtype=str(value.dtype))
    else:
        result.update(columns=list(value.columns),dtypes=[str(x) for x in value.dtypes])
    return result


def save_selected(folder,name,value):
    import pandas as pd
    path=folder/(name+'.parquet')
    if path.exists() or path.is_symlink():
        raise ValueError('Selected input artifact must be new')
    schema=selected_schema(value)
    frame=value.to_frame(name='__series_value__') if isinstance(value,pd.Series) else value
    frame.to_parquet(path,index=True)
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    return dict(path=str(path.relative_to(folder.parent)),sha256=sha_file(path),
        selected_sha256=digest(value),schema=schema)


def validate_selected(bars,index,dividends,rate,tickers):
    import pandas as pd
    if not isinstance(bars,pd.DataFrame) or list(bars.columns)!=['ticker','vremya','open','high','low','close','volume']:
        raise ValueError('Exact selected price schema required')
    if set(bars.ticker)!=set(tickers) or bars.empty:
        raise ValueError('Selected panel ticker coverage changed')
    if not isinstance(dividends,pd.DataFrame) or list(dividends.columns)!=['ticker','last_cum','dps']:
        raise ValueError('Explicit selected DPS mandatory; None forbidden')
    if not isinstance(index,dict) or set(index)!={'days','intraday'}:
        raise ValueError('Explicit selected raw/daily index mandatory')
    if any(not isinstance(index[k],pd.Series) for k in index) or not isinstance(rate,pd.Series):
        raise ValueError('Explicit index/rate Series mandatory; None forbidden')


def load_selected(config,native,out):
    import pandas as pd
    if config['stage']!='R_ONLY' or config['role']!='independent' or config['end']!='2021-12-30':
        raise PermissionError('Independent selected pass only accepts fixed R cutoff')
    if config['tickers']!=list(native.D.BUMAGI) or config['tf']!='M10' or config['permitted_rezhim']!='razrabotka':
        raise ValueError('Fixed17 M10 panel changed')
    routes=config['routes'];expected={*(f'M10_{t}' for t in config['tickers']),
        'imoex','dividendy','stavka','stavka_cbr','goals'}
    if set(routes)!=expected:
        raise ValueError('Exact22 selected source routes required')
    IO.validate_genuine_paths(config,native)
    folder=Path(out)/'selected';folder.mkdir(exist_ok=False)
    proof,refs,parts={},{},[]
    for ticker in config['tickers']:
        key='M10_'+ticker
        table,proof[key]=IO.read_prices(routes[key],ticker,config['end'],native)
        if not isinstance(table,pd.DataFrame) or table.empty or set(table.ticker)!={ticker}:
            raise ValueError('Per-source ticker/type/coverage changed')
        refs[key]=save_selected(folder,key,table);parts.append(table)
    index,proof['imoex']=IO.read_index(routes['imoex'],config['end'],native)
    dividends,proof['dividendy']=IO.read_dividends(routes['dividendy'],config['end'])
    rate,proof['rate']=IO.read_rate(routes['stavka_cbr'],routes['stavka'],config['end'],native)
    bars=pd.concat(parts,ignore_index=True)
    validate_selected(bars,index,dividends,rate,config['tickers'])
    for key,value in dict(index_days=index['days'],index_bars=index['intraday'],dividends=dividends,rate=rate).items():
        refs[key]=save_selected(folder,key,value)
    data,proof['goals']=IO.read_consistent(routes['goals'],lambda f:f.read())
    if hashlib.sha256(data).hexdigest()!=config['goal_sha256']:
        raise ValueError('Goal input SHA changed')
    goals=parse_goals(data)
    with (folder/'goals.csv').open('xb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    refs['goals']=dict(path='selected/goals.csv',sha256=hashlib.sha256(data).hexdigest(),values=goals)
    hashes={k:refs[k]['selected_sha256'] for k in refs if k!='goals'}
    market=native.D.sobrat_rynok(bars,index['days'],rate,'M10','razrabotka',config['end'],
        hashi=hashes,dividendy=dividends,indeks=index['intraday'])
    evidence=dict(inputs=proof,selected_sha256=hashes,market_sha256=digest(market))
    durable_json(folder/'manifest.json',dict(selected_refs=refs,input_proof=evidence))
    return dict(market=market,index_bars=index['intraday'],dividends=dividends,rate=rate,
        goals=goals,input_proof=evidence,selected_refs=refs)
