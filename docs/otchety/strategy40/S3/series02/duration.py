"""Descriptive analysis of previously published trades. No candidate simulation."""
import hashlib
from pathlib import Path
import json
import numpy as np


def data():
    parent = Path(__file__).resolve().parents[1]
    tape = parent.parents[3]/'data/run/strategy40/S3/98/01/K1.npz'
    journal = [json.loads(r) for r in (parent/'log98.jsonl').read_text().splitlines()]
    assert hashlib.sha256(tape.read_bytes()).hexdigest()==next(
        r['output'] for r in journal if r.get('name')=='K1')
    with np.load(tape) as raw:
        table = raw['trades']
        assert abs(table[:,3].sum()-100*(raw['gross']-raw['fee']).sum())<1e-8
        return table


def summarize(t):
    closed = t[t[:,4]==0]
    d = closed[:,2]//9-closed[:,1]//9
    for low,high in [(-1,1),(1,5),(5,20),(20,100000)]:
        row = closed[(d>low)&(d<=high)]
        s = 0
        for j in np.unique(row[:,0]):
            s = max(s,row[row[:,0]==j,3].sum())
        print(low,high,len(row),int((row[:,3]>0).sum()),f'{row[:,3].sum():.3f}',
              f'{row[:,3].sum()-s:.3f}',len(np.unique(row[:,0])))
    print('edge',t[t[:,4]>0,3].sum())


if __name__=='__main__':
    summarize(data())
