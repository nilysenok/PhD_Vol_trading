"""Freeze daily training overlap references of all openings through 131."""
import json
from control import HERE, s4, pd, np, START, END
from accept import sha
from pathlib import Path


def daily(df):
    assert df.date.min()>=START and df.date.max()<=END
    x=df.assign(net=df.g_close-df.cost).groupby('date')[['pos','net']].sum()/17
    return x.assign(pos=x.pos.abs()>0)


def cache():
    h=json.loads(Path('/tmp/ROUND50_TRAIN_INPUTS_FULL154.json').read_text())['history']
    all_series={}
    for name,p in h.items():
        path=Path(p['path'])
        assert sha(path)==p['sha256']
        df=pd.read_parquet(path,filters=[('date','>=',START),('date','<=',END)])
        all_series[name]=daily(df)
    all_series['S4_G50A-a2+dv']=daily(s4())
    assert len(all_series)==155
    (HERE/'u6.json').write_text(json.dumps({k:v['sha256'] for k,v in h.items()},indent=2)+'\n')
    pd.concat(all_series,axis=1).to_parquet(HERE/'u6.parquet')


def compare(q):
    ref=pd.read_parquet(HERE/'u6.parquet')
    a=daily(q)
    result=[]
    for k in ref.columns.levels[0]:
        x,y=a.align(ref[k].dropna(),join='inner',axis=0)
        left,right=x.pos.values.astype(bool),y.pos.values.astype(bool)
        overlap=float((left&right).sum()/max(1,(left|right).sum()))
        rho=float(x.net.corr(y.net)) if y.net.std()>0 and x.net.std()>0 else -1.
        result.append((k,overlap,rho))
    return dict(n=len(result),near=max(result,key=lambda r:r[2]),blocked=[r for r in result if min(r[1:])>=.99])


if __name__=='__main__':
    cache()
