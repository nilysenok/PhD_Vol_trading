"""К641Д. Reconcile nested support counts without constructing predictions."""
import sys
import subprocess
import numpy as np
import pandas as pd
from . import screen638 as run, queue638 as g
from .queue636 import normalized


def stages(axis,raw,days):
    pos = axis.searchsorted(days)-1
    if (pos<0).any():
        raise ValueError('calendar')
    bars = raw[pos]
    r = bars[...,0]
    info = normalized(r)[0][:,:,2]>0
    k,extent,count,s,peak = g.peak(r)[:5]
    P,Q = g.typical(raw,pos)
    idx = np.maximum(1,k)[:,:,None]+np.arange(-1,2)
    def pick(values,lag=0):
        return np.take_along_axis(values,(idx+lag)%51,axis=2)
    direct = peak&(pick(bars[...,1])>0).all(axis=2)&(pick(P)>0).all(axis=2)&(pick(Q)>0).all(axis=2)
    both = direct&(pick(P,25)>0).all(axis=2)&(pick(Q,25)>0).all(axis=2)
    x = g.signals(axis,raw,days)[0]
    active = both&(x[:,:,0]>=8)
    np.testing.assert_array_equal(x[:,:,2],active)
    flags = np.stack((np.ones_like(peak),info,peak,direct,both,active),axis=2)
    if (flags[:,:,1:]&~flags[:,:,:-1]).any():
        raise ValueError('inclusion')
    return flags


def census(panel,axis,raw):
    names = sorted(panel.ticker.unique())
    rows = []
    for b in run.blocks(2016)[:-1]:
        beg,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days = axis[(axis>=beg)&(axis<=end)]
        flags = stages(axis,raw,days)
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        for h in run.f.H:
            y,v = run.p.labels(sub,days,names,h)
            mask = g.admissible(names,y,v)&(y>0)
            counts = (flags&mask[:,:,None]).sum(axis=0)
            for name,t in zip(names,counts):
                rows.append(dict(block=str(b),h=h,ticker=name,
                            **dict(zip(('total','grid','peak','direct','both','active'),t))))
    return pd.DataFrame(rows)


def run_census(check):
    run.guard(636,True,638)
    path = 'docs/plany/gibrid/kartochki/K641_D.md'
    git = subprocess.check_output(['git','show','HEAD:'+path])
    if git!=(run.ROOT/'kartochki/K641_D.md').read_bytes():
        raise ValueError('card')
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_coverage638.py'],check=True)
    t = census(*g.panel_data('2016-12-31'))
    q = pd.read_csv(run.DIR/'support.csv').query("branch=='full'").set_index(['block','h'])
    assert len(t)==204 and not t.duplicated(['block','h','ticker']).any()
    pd.testing.assert_series_equal(t.groupby(['block','h']).active.min(),q.personal.sort_index(),check_names=False)
    print(t.query('active==0').to_string(index=False))
    path = run.DIR/'coverage_diag.csv'
    raw = t.to_csv(index=False).encode()
    if check:
        if path.read_bytes()!=raw:
            raise ValueError('mismatch')
    else:
        with path.open('xb') as f:
            f.write(raw)


if __name__=='__main__':
    run_census('--check' in sys.argv)
