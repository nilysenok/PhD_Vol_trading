"""Restrict trade-size information to the existing price tape. No additional feed."""
import sys
import json
from unittest.mock import patch
import pandas as pd
import numpy as np
import gated
from panel70 import demand,o,DEST

manifest = {}


def prepare(f,g):
    demand(manifest.get("started") is True,"volume requires trial START")
    number,attempt,identity = manifest['binding']
    path = gated.series.ROOT/str(number)/attempt/'journal.jsonl'
    demand((path.stat().st_dev,path.stat().st_ino)==identity,"journal replaced")
    records = [json.loads(x) for x in path.read_text().splitlines()]
    demand(records[0]==manifest['first'] and [r['event'] for r in records]==['START','PANEL'],
           "requires current START and PANEL")
    h = pd.read_parquet(DEST/'h1.parquet')
    day = h.datetime.dt.normalize()
    col = pd.Index(o.T).get_indexer(h.ticker)
    row = f.ds.get_indexer(day)*9+h.datetime.dt.hour.to_numpy()-10
    demand((row>=0).all() and (col>=0).all() and len(row)==np.isfinite(g['c']).sum(),'V labels')
    for key in ('open','close','high','low'):
        np.testing.assert_array_equal(g[key[0]][row,col],h[key].to_numpy())
    raw = np.full_like(g['c'],np.nan)
    raw[row,col] = h.volume.to_numpy()
    shift = np.array([5000 if s=='VTBR' else 1 for s in o.T])
    g['v'] = np.where(raw>0,raw/shift,np.nan)
    g['raw'] = raw
    demand(np.isfinite(raw[row,col]).all() and (raw[row,col]>=0).all(),'negative or missing quantity')
    daily = h.groupby([day,h.ticker]).volume.sum().unstack().reindex(index=f.ds,columns=o.T).fillna(0)
    np.testing.assert_allclose(np.nansum(g['v'].reshape(-1,9,17),axis=1),daily.to_numpy()/shift,
                               rtol=1e-12,atol=1e-10)
    fraction = np.isfinite(g['v']).sum(0)/np.isfinite(g['o']).sum(0)
    demand(min(fraction)>=.99,'quantity coverage')
    manifest.update(valid=dict(zip(o.T,fraction)),bars=len(row),windows={})


def calculate(g,rule,check=True):
    result = {}
    seen = {}
    total = 0
    for j in range(g['o'].shape[1]):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        x = tuple(g[k][t,j] for k in ('h','l','c'))
        v = g['v'][t,j]
        go,ok = rule(t,*x,v)
        if check:
            other,valid = rule(t,*x,v*(5000 if o.T[j]=='VTBR' else 2**(j+1)))
            for k in go:
                np.testing.assert_array_equal(other[k],go[k])
        needed = g['right'][t,j]&g['k'][t,j]
        total += needed.sum()
        for k,r in go.items():
            support = ok[k[0]]
            if k not in result:
                result[k] = np.zeros_like(g['k'])
            result[k][t,j] = (~support)|r
        for k,mask in ok.items():
            seen[k] = seen.get(k,0)+np.count_nonzero(mask&needed)
    for k,c in seen.items():
        demand(total and c/total>=.9,'window coverage '+k)
        if 'windows' in manifest:
            if k in manifest['windows']:
                demand(manifest['windows'][k]==[int(c),int(total)],'coverage')
            manifest['windows'][k] = [int(c),int(total)]
    return {},result


def trial(folder,emit,trial_number,attempt):
    path = folder/'journal.jsonl'
    demand(folder==gated.series.ROOT/str(trial_number)/attempt and path.is_file(),"log missing")
    rows = path.read_text().splitlines()
    demand(len(rows)==1,"single START")
    first = json.loads(rows[0])
    demand(first['event']=='START' and first['number']==trial_number and first['attempt']==attempt,
           "matching START required")
    demand(not manifest,'active session')
    try:
        manifest.update(started=True,first=first,
                        binding=(trial_number,attempt,(path.stat().st_dev,path.stat().st_ino)))
        return gated.calc(folder,emit,trial_number)
    finally:
        manifest.clear()


def run(n,attempt):
    original = gated.market
    def active(folder,emit,number):
        demand(number==n,"trial identifier")
        return trial(folder,emit,number,attempt)
    def market(f,books):
        volume = {k:manifest[k] for k in ('valid','bars','windows')}
        return dict(original(f,books),volume=volume)
    with patch.object(gated,'market',market),patch.object(gated.series,"calc",active):
        gated.series.main(n,attempt)


if __name__=='__main__':
    import liquid
    liquid.run(int(sys.argv[1]),sys.argv[2])
