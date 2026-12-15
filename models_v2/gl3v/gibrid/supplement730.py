"""K733D. Reconstruct only missing attributions from the sealed K733 stream."""
import hashlib
import subprocess
import sys
import numpy as np
import pandas as pd
from .screen730 import DIR,guard,p,prev,g
from .screen686 import blocks


def primary(y,pred):
    keys=dict(zip(g.prior.CHANNELS.values(),g.CHANNELS.values()))
    rows=list(g.prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})))
    for row in rows:
        row['signal']=keys[row['signal']]
    if [r['signal'] for r in rows]!=['AR','TR','MR']:
        raise ValueError('primary signals')
    return rows


def main(check):
    guard(729,True,730)
    data=subprocess.check_output([sys.executable,'-W','error','-m',
        'models_v2.gl3v.gibrid.screen730','--check','--release','--stream'])
    if len(data)!=9241200 or hashlib.sha256(data).hexdigest()!='5e9462450e8859e1c65efc6dc3225d4f2c35cfb74692c1cb7443a808408ffdb8':
        raise ValueError('packet')
    def read(name):
        return pd.read_csv(DIR/(name+'.csv'),dtype={'block':str},float_precision='round_trip')
    out=[]
    offset=0
    for (branch,block,h),d in read('ledger').groupby(['branch','block','h'],sort=False):
        if block=='2015Q1' and h==1:
            yr={'full':2016,'T2019':2018}[branch]
            panel=prev.source(str(yr)+'-12-31')
            names=sorted(panel.ticker.unique())
        b=next(z for z in blocks(yr) if str(z)==block)
        sub=panel[panel.date<=b.end_time]
        days=np.unique(sub[sub.date>=b.start_time].date.to_numpy('datetime64[D]'))
        y,v=p.labels(sub,days,names,h)
        pred={}
        for row in d.itertuples():
            chunk=data[offset:offset+row.days*17*8]
            if hashlib.sha256(chunk).hexdigest()!=row.sha256:
                raise ValueError('matrix')
            pred[row.rule]=np.frombuffer(chunk,dtype='<f8').reshape(len(days),17)
            offset+=len(chunk)
        for rec in primary(y,pred):
            out.append(dict(branch=branch,block=block,h=h,**rec))
    frame=pd.DataFrame(out)
    if offset!=len(data) or len(frame)!=162:
        raise ValueError('coverage')
    ix=['branch','block','h','signal']
    old=read('decomposition').query("signal=='AR'")
    pd.testing.assert_frame_equal(old.set_index(ix),frame.query("signal=='AR'").set_index(ix),
                                  check_exact=False,atol=1.e-11,rtol=0.)
    gains=read('gains').query("parent=='XP'")
    pd.testing.assert_series_equal(frame.set_index(ix).gain,gains.set_index(ix).gain,
                                  check_exact=False,atol=1.e-11,rtol=0.)
    path=DIR/'decomposition_main.csv'
    raw=frame.to_csv(index=False).encode()
    if check:
        if path.read_bytes()!=raw:
            raise ValueError('replay')
    else:
        with path.open('xb') as f:
            f.write(raw)
    print(len(out),hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main('--check' in sys.argv)
