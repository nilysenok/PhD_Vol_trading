"""Upper row counts and a fixed, nonfinancial stress payload for C131."""
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
KRUGI = PROJECT.parent / 'PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi'
TEMP = PROJECT / 'data/run/strategy40/S6'
SYMBOLS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
DAYS = (date(2021, 12, 31) - date(2014, 1, 1)).days
WEEK = int(np.busday_count('2014-01-01', '2021-12-31'))
D = DAYS * len(SYMBOLS)
W = WEEK * len(SYMBOLS)
RAW, STD = D * 144, W * 54
RW = int(np.busday_count('2015-01-01','2021-12-31'))*17
RD = (date(2021,12,31)-date(2015,1,1)).days*17
E_ALL = 22*W
E_CUT = min(E_ALL,22*RW+2*17)
ANALYSIS = dict(amount=189, cell=630, daily=7*RD, delta=18, flow=12*RW,
                gate=87, hours=3084, joint=4*DAYS, loss=120, match=6*RW,
                member=5*RW, night=5*RW, pair=4*RW, risk=119, trade=7*RW)
ROLES = ('author', 'independent')
ORDER = 'CTRL REF118 BASE LEFT RIGHT OLD DAY T'.split()
VIEWS = ('original_unmasked_standard', 'original_cut_standard',
         'normalized_cut_standard', 'normalized_cut_fullraw', 'primary')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(test, why):
    if not test:
        raise ValueError(why)


def limit(policy, view, table):
    if policy == 'analysis':
        return ANALYSIS[table]
    ctrl = policy == 'CTRL'
    require(policy in ORDER and view in (VIEWS[:-1] if ctrl else VIEWS[-1:]), 'policy/view')
    night, day = int(policy != 'DAY'), int(policy != 'REF118')
    positions = STD if view in VIEWS[:3] else RAW
    # E publishes the aggregate binary series. See LIMITS2.md for both signal windows.
    trades = (E_ALL if view==VIEWS[0] else E_CUT) if ctrl else RW
    ranked = E_CUT if ctrl else trades
    events = 0 if ctrl else W*(day+night)
    if table.startswith('c105_rate_'):
        return DAYS
    return dict(positions=positions, dni=D, best5_reduced_days=D, rate=DAYS, source_calendar=DAYS,
                trades=trades, best5_ranking=ranked, best5_selected=(ranked+19)//20,
                ledger=2*trades, events=events, decisions=events, flags=events,
                orders=RW, edges=RW, crossings=night*W*36*2, evening=night*W, day_hours=day*W*6,
                source_native=STD, source_common=D)[table]


def inventory(role):
    doc = json.loads((HERE/'wave-schemas.json').read_bytes())
    proof = (HERE/'wave-positive-02.jsonl').read_bytes()
    require(sha(proof) == doc['proof'], 'schema proof')
    published = next(o['files'] for o in map(json.loads, proof.splitlines())
                     if o.get('role') == role and o['event']=='ROLE')
    items = {}
    for key, record in doc['tables'][role].items():
        name = Path(key)
        require(record['sha256'] == published[key]['sha256'], 'source publication')
        if name.parts[0]=='analysis':
            policy, view = 'analysis', ''
        else:
            policy = bytes.fromhex(name.parts[1].split('_')[1]).decode()[5:-3]
            view = name.parts[2]
        table = name.stem
        require(record['rows'] <= limit(policy, view, table), 'underestimated '+key)
        fields = doc['schemas'][record['schema']]
        tag = (policy,view,table)
        require(tag not in items, 'nonunique table')
        items[tag] = fields
    require(len(items)==232 and sum(k[2]=='positions' for k in items)==11, 'table inventory')
    return sorted(items.items(), key=lambda x: ((ORDER+['analysis']).index(x[0][0]),
                  (VIEWS+('',)).index(x[0][1]), x[0][2]))


def market(n, seed, original):
    """Random integer ticks, varying volume, sparse dividends and irregular binary holdings."""
    gen = np.random.default_rng(20261220)
    width = 54 if n==STD else 144
    dates = (pd.bdate_range if width==54 else pd.date_range)('2014-01-01','2021-12-30')
    rows = len(dates)*width
    bar = np.tile(np.arange(rows), 17)
    day = bar//width
    minute = (bar%width*10+(600 if width==54 else 0)).astype('int32')
    den = dates.to_numpy(dtype='datetime64[ns]')[day]
    time = den+minute.astype('timedelta64[m]')
    prices = gen.integers(100000,120000,n, dtype=np.int32)
    scale = np.full(n,.001)
    if original:
        scale[3*rows+rows//2:4*rows] *= 10
    op = prices*scale
    cl = (prices+gen.integers(-100,101,n,dtype=np.int32))*scale
    high = np.maximum(op,cl)+gen.integers(1,100,n,dtype=np.int32)*scale
    low = np.minimum(op,cl)-gen.integers(1,100,n,dtype=np.int32)*scale
    volume = gen.integers(1,1000000,n,dtype=np.int32).astype(float)
    if original:
        volume[3*rows+rows//2:4*rows] /= 10
    position = np.random.default_rng(seed).integers(0,2,n,dtype=np.int8).astype(float)
    pay = (bar%997 == 0)
    return dict(ticker=np.repeat(np.asarray(SYMBOLS,object),rows),bar=bar,den=den,vremya=time,
                decision_time=time+np.timedelta64(10,'m'), i_dnya=day,i_setki=bar,minute=minute,
                open=op,close=cl,high=high,low=low,volume=volume,typical=(cl+high+low)/3,
                vplus=volume,div=pay*.017,zapret_div=pay,position=position)


def column(col, kind, n, seed, table):
    rng = np.random.default_rng(seed)
    if not n:
        return np.empty(0,dtype={'string':object,'null':object,'timestamp[ns]':'datetime64[ns]',
                                 'double':float}.get(kind,kind))
    if kind=='string':
        if col in ('ticker','i'):
            return np.asarray(SYMBOLS,object)[np.arange(n)*17//n]
        if col=='stats':
            def stats():
                return json.dumps(dict(bars=rng.integers(0,RAW//17,72).tolist(),
                    z=[float(z).hex() for z in rng.uniform(10,1000,72)],
                    **{k:str(int(rng.integers(-10**9,10**9))) for k in 'ABF'}),
                    sort_keys=True,separators=(',',':'))
            return np.array([stats() for i in range(n)],object)
        if col in ('source','source_id'):
            return np.array([f'C131|S6|{i%17:04d}|{i:08d}|{seed:08x}|{i*104729:013d}' for i in range(n)],object)
        return rng.choice(np.array('filled div pending selected expired cap'.split(),object),n)
    if kind=='timestamp[ns]':
        # Ordered times on a 10-minute grid, always inside the generated interval.
        return (np.datetime64('2014-01-01','ns')+(np.arange(n)%(DAYS*144)*10).astype('timedelta64[m]'))
    if kind=='bool':
        return rng.integers(2,size=n,dtype=np.int8).astype(bool)
    if kind in ('int32','int64','int8'):
        if col in ('rank','bar','trade_id'):
            return np.arange(n,dtype=kind)
        return rng.integers(-1 if kind=='int8' else 0, 2 if kind=='int8' else 256,n,dtype=kind)
    require(kind=='double','unexpected generated type '+kind)
    if col in ('old_x','x','delta_x','ves','fee','komissiya','oborot','storona'):
        return rng.integers(2,size=n,dtype=np.int8).astype(float)
    if col in ('cena_vhoda','cena_vyhoda','weight','typical','price'):
        return rng.integers(50000,150000,n)/1000.
    if table in ('positions','source_native') and col not in ('Wstd','vwap_den','vwap_ned','vwap_mes','ind_izm'):
        return np.repeat(rng.random(W),54)
    return rng.random(n)


def dataset(tag, fields):
    p, v, t = tag
    n = limit(*tag)
    # Only identical source tables share a seed. Every position path has its own seed.
    seed = int(sha('/'.join(tag).encode())[:8],16)
    if t in ('source_native','source_common','evening','day_hours','crossings','source_calendar') or t.startswith('c105_'):
        seed = 131
    if t=='positions':
        fixed = market(n,seed,v.startswith('original'))
        seed = 132
    else:
        fixed = {}
    columns = {c:fixed[c] if c in fixed else column(c,k,n,seed+i,t)
               for i,(c,k,_) in enumerate(fields)}
    frame = pd.DataFrame(columns,copy=False)
    require([[f.name,str(f.type),f.nullable] for f in pa.Schema.from_pandas(
        frame,preserve_index=False)]==fields,'schema changed '+str(tag))
    return frame


def serialize(tag, fields):
    frame = dataset(tag,fields)
    special = tag[-1]=='positions'
    opts = dict(row_group_size=len(frame)) if special else {}
    raw = frame.to_parquet(index=False,engine='pyarrow',compression='zstd',compression_level=5,**opts)
    parsed = pq.ParquetFile(pa.BufferReader(raw))
    require(parsed.metadata.num_rows==len(frame) and (not special or parsed.num_row_groups==1),'rows')
    return raw, tuple((col,str(dtype)) for col,dtype in frame.dtypes.items())
