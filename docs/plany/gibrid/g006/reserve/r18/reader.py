"""Closed, explicitly gated historical IO. Imports are inert."""
from pathlib import Path
from datetime import date,timedelta
import hashlib,json,subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[5]
DOCS=HERE.parents[2]
S01=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
ENDS={'E2016':'2016-12-31','E2018':'2018-12-31'}
TAGS={'E2016':'full','E2018':'T2019'}
ALLOW_TOKEN=None


def file_sha(path):
    path=Path(path)
    if path.absolute()==S01.absolute():raise PermissionError('whole S01 byte hashing forbidden')
    historical=(path.parent==DOCS/'g006'/'cache' or
                (path.parent==DOCS/'g006/reserve/r17/out' and path.name!='FORECAST_SEAL.json.gz'))
    if historical and ALLOW_TOKEN is None:
        raise PermissionError('no historical cache read before signal')
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def authorize(token):
    if not token:raise PermissionError('owner history signal required')
    path=HERE/'R18_SOURCE_LOCK.json'
    if file_sha(path)!=token:raise PermissionError('source lock token mismatch')
    if Path.cwd().resolve()!=REPO or REPO.name!='PhD_Vol_trading_gl3v_gibrid':
        raise PermissionError('wrong copy')
    if subprocess.check_output(['git','branch','--show-current'],text=True).strip()!='gl3-v-gibrid':
        raise PermissionError('wrong branch')
    lock=json.loads(path.read_text())
    if len(lock['normalized_S01'])!=34 or len(lock['selected_matrices'])!=54:
        raise PermissionError('incomplete published source lock')
    if any(not c.get('compressed_sha256') for c in lock['caches']):
        raise PermissionError('missing compressed source SHA')
    frozen=json.loads((HERE/'CODE_SHA.json').read_text())
    for name,expected in frozen['files'].items():
        local=HERE/name
        if Path(name).name!=name or file_sha(local)!=expected:
            raise PermissionError('own code freeze mismatch')
    global ALLOW_TOKEN
    ALLOW_TOKEN=token
    return lock


def require(branch):
    if ALLOW_TOKEN is None:raise PermissionError('history unopened before authorization')
    if branch not in ENDS:raise ValueError('outside two early prefixes')


def source(branch,before=None,hash_scan=False,dates_only=False):
    require(branch)
    import pyarrow.dataset as ds
    return filtered(ds.dataset(S01,format='parquet'),branch,before,hash_scan,dates_only)


def filtered(dataset,branch,before=None,hash_scan=False,dates_only=False):
    # Generic helper used on owned synthetic parquet only before authorization.
    import pandas as pd
    import pyarrow.dataset as ds
    from constants import NAMES
    if branch not in ENDS:raise ValueError('outside two early prefixes')
    end=pd.Timestamp(ENDS[branch])+pd.Timedelta(days=1)
    if before is not None:
        if pd.Timestamp(before)>end:raise ValueError('cut beyond authorized prefix')
        end=pd.Timestamp(before)
    if end<=pd.Timestamp('2014-01-01'):raise ValueError('empty source interval')
    expr=(ds.field('date')>=pd.Timestamp('2014-01-01'))&(ds.field('date')<end)&ds.field('ticker').isin(NAMES)
    if hash_scan and dates_only:raise ValueError('incompatible source projections')
    cols=['ticker','date'] if dates_only else ['ticker','date','rv','jump','bv'] if hash_scan else ['ticker','date','rv','jump']
    data=materialize(dataset,cols,expr).sort_values(['ticker','date']).reset_index(drop=True)
    if data.duplicated(['ticker','date']).any() or not data.date.lt(end).all():raise ValueError('source filter/key failure')
    return data


def verify_normalized(branch,lock):
    require(branch)
    import pandas as pd
    frame=source(branch,hash_scan=True)
    refs={r['ticker']:r['source_sha'] for r in lock['normalized_S01'] if r['end']==ENDS[branch]}
    for name in refs:
        own=frame[frame.ticker.eq(name)].reset_index(drop=True)
        sha=hashlib.sha256(pd.util.hash_pandas_object(own,index=False).to_numpy().tobytes()).hexdigest()
        if sha!=refs[name]:raise ValueError('A558 normalized prefix mismatch')
    # Full RV frame does not leave this scanner or enter fit/query.
    return len(refs)


def load_prices(branch,lock):
    require(branch)
    entry=next(r for r in lock['caches'] if r['end']==int(ENDS[branch][:4]))
    path=DOCS/entry['path']
    if file_sha(path)!=entry['compressed_sha256']:raise ValueError('cache compressed SHA')
    # Explicitly approved canonical reader. No invocation before owner signal.
    from models_v2.gl3v.gibrid import cache621
    values,meta=cache621.load(TAGS[branch])
    keep={}
    for (tag,h,block),matrices in values.items():
        if h!=22:continue
        keep[block]={rule:matrices[rule] for rule in ('B','XP','T')}
    expected=[r for r in lock['selected_matrices'] if r['branch']==TAGS[branch]]
    for r in expected:
        a=keep[r['block']][r['rule']]
        if a.shape!=(int(r['days']),17) or hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()!=r['sha256']:
            raise ValueError('selected h22 matrix mismatch')
    return keep


def materialize(dataset,columns,expression):
    """Projection/filter applied by Arrow before materializing pandas."""
    return dataset.to_table(columns=columns,filter=expression,use_threads=False).to_pandas()
