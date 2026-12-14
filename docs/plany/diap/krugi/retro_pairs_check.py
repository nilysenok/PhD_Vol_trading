"""Independently match recorded R campaigns and aggregate drawdowns."""
from pathlib import Path
from functools import lru_cache
import datetime
import hashlib
import json
import math
import os
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent/'state/retro_pairs_check.json'
SHA = {}


def audit(p, expected=None):
    if p.resolve()!=p or ROOT not in p.parents:
        raise ValueError('archive outside worktree')
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    SHA[str(p.relative_to(ROOT))] = actual
    if expected and expected!=actual:
        raise ValueError('artifact mismatch')
    return actual


def log(status, **details):
    with OUT.with_suffix('.jsonl').open('a') as f:
        f.write(json.dumps(dict(stamp=datetime.datetime.now().astimezone().isoformat(),
                                status=status,**details))+'\n')
        f.flush()
        os.fsync(f.fileno())


def read(root,ref):
    p = root/ref['path']
    if root not in p.parents:
        raise ValueError('foreign artifact')
    audit(p,ref['sha256'])
    rows = pd.read_parquet(p)
    assert len(rows)==ref['rows']
    return rows


def aggregates(days):
    panel = days.pivot(index='den',columns='ticker',values='net').sort_index().fillna(0.)
    assert len(panel.columns)==17
    losses = panel.sum(axis=1).clip(upper=0.)
    sync = (panel<0.).sum(axis=1)>=3
    drops, joint = [], []
    for t in panel:
        path = panel[t].cumsum()
        below = path-path.cummax()
        end = below.idxmin()
        peak = path.loc[:end].idxmax()
        use = (panel.index>peak)&(panel.index<=end)
        assert abs(below.min()-math.fsum(panel.loc[use,t]))<2e-12
        drops.append(float(below.min()))
        joint.append(math.fsum(panel.loc[use & sync,t]))
    return dict(loss=math.fsum(losses),sync_loss=math.fsum(losses[sync]),
                dd=math.fsum(drops),sync_dd=math.fsum(joint))


def retain(f,col):
    time = pd.to_datetime(f[col])
    assert time.notna().all() and time.min().year>=2014 and time.max()<pd.Timestamp('2021-12-31')
    return f.loc[time>=pd.Timestamp('2015-01-01')].copy()


@lru_cache(None)
def extract(n,key):
    root = ROOT/f'data/run/diap_c{n}_independent_01/selected'
    life = root/'lifecycle.jsonl'
    audit(life)
    rows = list(map(json.loads,life.read_text().splitlines()))
    name = f'C{n}:'+key
    row, = [r for r in rows if r['status']=='SUCCESS' and r['name']==name]
    manifest = root/row['manifest']
    audit(manifest,row['manifest_sha256'])
    m = json.loads(manifest.read_text())
    assert m['name']==name
    view = 'normalized_cut_fullraw' if key.startswith('CTRL') else 'primary'
    refs = m['views'][view]['artifacts']
    d = retain(read(root,refs['dni']),'den')
    t = retain(read(root,refs['trades']),'vhod').set_index('trade_id',verify_integrity=True)
    best = read(root,refs['best5_selected']).set_index('trade_id',verify_integrity=True)
    assert best.removed.all() and best.index.isin(t.index).all()
    for col in ('ticker','vhod','rezultat'):
        assert t.loc[best.index,col].eq(best[col]).all()
    t['rest'] = t.rezultat.mask(t.index.isin(best.index),0.)
    grouped = t.groupby(['ticker',t.vhod.dt.normalize().rename('day')])
    summary = grouped.agg(first=('vhod','min'),net=('rezultat','sum'),rest=('rest','sum'))
    assert abs(math.fsum(t.rezultat)-math.fsum(summary.net))<=2e-12
    early = t.vhod.dt.hour<18
    return summary, aggregates(d), math.fsum(t.rezultat[early]), math.fsum(t.rezultat[~early])


def compare(n, label):
    a,aa,_,_ = extract(n,label)
    b,bb,early,late = extract(n,('B0-' if n==121 else 'CTRL-')+label[:2])
    combo = a.join(b,lsuffix='_a',rsuffix='_b',how='outer')
    shared = combo.first_a.notna() & combo.first_b.notna()
    masks = dict(candidate=combo.first_b.isna(),control=combo.first_a.isna(),
                 common=shared,earlier=combo.first_a<combo.first_b,
                 same=combo.first_a==combo.first_b,later=combo.first_a>combo.first_b)
    groups = {}
    for key,mask in masks.items():
        rows = combo.loc[mask]
        groups[key] = dict(n=len(rows),a=math.fsum(rows.net_a.dropna()),b=math.fsum(rows.net_b.dropna()),
                           a_rest=math.fsum(rows.rest_a.dropna()),b_rest=math.fsum(rows.rest_b.dropna()))
    for col,value in groups['common'].items():
        assert abs(value-math.fsum(groups[k][col] for k in ('earlier','same','later')))<=2e-12
    assert abs(early+late-groups['common']['b']-groups['control']['b'])<=2e-12
    assert len(combo)==sum(groups[k]['n'] for k in ('common','candidate','control'))
    return dict(groups=groups, early=early,late=late,a=aa,b=bb)


def main():
    log('START',source=audit(Path(__file__).resolve()),card=audit(HERE.parent/'kartochki/RETRO_R_PAIRS.md'))
    report = {}
    for n,ids in [(117,[3]),(118,[1]),(121,[1,2,3])]:
        for strategy in ('S5','S6'):
            for i in ids:
                key = f'{strategy}-{i}'
                report[f'C{n}:'+key] = compare(n,key)
    assert len(report)==10 and extract.cache_info().misses==16
    for target,data in [(OUT,report),(OUT.with_suffix('.sha256.json'),SHA)]:
        text = json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n'
        if target.exists():
            if target.read_text()!=text:
                raise ValueError('immutable mismatch')
        else:
            with target.open('x') as out:
                out.write(text)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    log('PASS',sha256=digest,books=16,pairs=len(report))
    print(len(report),digest)


if __name__=='__main__':
    try:
        main()
    except BaseException as e:
        log('ERROR',details=repr(e))
        raise

