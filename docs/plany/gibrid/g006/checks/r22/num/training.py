"""Canonical training composition and explicit maturity checks."""
import hashlib
from portable import canonical, Stop,frac

FIELDS = ['branch','source_block','s','ticker','target_idx','v','received']


def export(records, branch, block, cut, ticker, model, bounds):
    keys=[]
    for row in records:
        if frac(row['Y'])<0 or (row['ticker']=='IRAO' and row['v']=='2015-01-20'):
            raise Stop('invalid training target')
        if type(row['target_idx']) is not int:
            raise Stop('target_idx must be integer')
        source_cut,source_stop = bounds[row['source_block']]
        if not (source_cut<=row['s']<source_stop and source_cut<=row['v']<source_stop
                and row['s']<row['v']<cut and row['v']<row['received']<=cut):
            raise Stop('training maturity or source block violated')
        if row['branch']!=branch or row['ticker']!=ticker:
            raise Stop('training key branch/ticker corrupted')
        keys.append([row[k] for k in FIELDS])
    encode=lambda rr:b''.join(canonical(r) for r in rr)
    return dict(branch=branch,block=block,cut=cut,ticker=ticker,model=model,
        n=len(keys),distinct=len({r[4] for r in keys}),
        min_s=min((r[2] for r in keys),default=None),max_s=max((r[2] for r in keys),default=None),
        min_v=min((r[5] for r in keys),default=None),max_v=max((r[5] for r in keys),default=None),
        max_received=max((r[6] for r in keys),default=None),
        common_keys_sha256=hashlib.sha256(encode(sorted(keys))).hexdigest(),
        original_order_sha256=hashlib.sha256(encode(keys)).hexdigest(),
        reason=None if keys else 'empty_training')
