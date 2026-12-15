"""Attribution by target date of the registered QLIKE differences, K728 §23."""
import subprocess
import sys
import hashlib
import pandas as pd
import numpy as np
from .screen725 import ROOT,DIR,guard,prev,p

def check_days():
    guard(723,True,725)
    ledger=pd.read_csv(DIR/'ledger.csv',dtype={'block':str})
    stream=subprocess.check_output([sys.executable,'-W','error','-m',
        'models_v2.gl3v.gibrid.screen725','--check','--release','--stream'])
    assert hashlib.sha256(stream).hexdigest()=='cf6390d8ad1e45b3070e27805a2067744e013adfb385f03bcbfebe335aaafceb'
    offset=0
    results=[]
    for (tag,block,h),d in ledger.groupby(['branch','block','h'],sort=False):
        data={}
        for row in d.itertuples():
            chunk=stream[offset:offset+row.days*17*8]
            offset+=len(chunk)
            assert hashlib.sha256(chunk).hexdigest()==row.sha256
            data[row.rule]=np.frombuffer(chunk,dtype='<f8').reshape(-1,17)
        if 'Q' in block:
            continue
        panel=prev.source(block+'-12-31')
        days=np.unique(panel.date.to_numpy('datetime64[D]'))
        days=days[days>=np.datetime64(block+'-01-01')]
        y,t=p.labels(panel,days,sorted(panel.ticker.unique()),h)
        ok=y>0
        dates,indices=np.unique(t[ok],return_inverse=True)
        for k in 'SVA':
            old,new=data['XP'],data[k]
            gain=y*(1/old-1/new)+np.log(old/new)
            v=np.bincount(indices,weights=(gain/(17*ok.sum(0)))[ok])
            score=d.set_index('rule').loss
            assert abs(v.sum()-(score.XP-score[k]))<1.e-11
            results.append(dict(branch=tag,block=block,h=h,rule=k,n=len(v),win=(v>0).sum(),
                    worst=str(dates[v.argmin()]),contribution=v.min(),without=v.sum()-v.min(),
                    changes=(v.sum()*(v.sum()-v)<0).sum()))
    assert offset==len(stream)
    table=pd.DataFrame(results)
    out=ROOT/'deep_725'/'dates.csv'
    with out.open('x') as file:
        table.to_csv(file,index=False)
    print(table.to_string(index=False))

if __name__=='__main__':
    check_days()
