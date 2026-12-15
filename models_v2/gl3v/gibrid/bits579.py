"""Export registered K582 inputs, independent of the target and scoring mask."""
import argparse
import pandas as pd
from . import krug579_581 as m


def inputs(end):
    x = m.prepare(end)[0]
    t = x[m.KEY].copy()
    t['u'] = x.groupby('ticker').date.shift()
    t['ready'] = x.ranks_ready.astype(int)
    for k in m.K:
        t[f'x{k}'] = x[m.X[k]].astype('Int64')
    for k in m.K:
        t[f't{k}'] = x.joint_signed.astype('Int64')
    if not t.iloc[:,4:].notna().eq(t.ready.eq(1),axis=0).all(axis=None):
        raise ValueError('inconsistent bit support')
    if not (t.u.isna()|t.u.lt(t.date)).all() or t.date.max()>pd.Timestamp(end):
        raise ValueError('dates')
    return t.sort_values(m.KEY).reset_index(drop=True)


def export(check):
    m.guard(579,True,579)
    prev = None
    for end in m.audit.ENDS:
        frame = inputs(end)
        if prev is not None:
            prefix = frame[frame.date.le(pd.Timestamp(last))].reset_index(drop=True)
            pd.testing.assert_frame_equal(prefix,prev,check_exact=True)
        last,prev = end,frame
    m.day.save(m.ROOT/'deep_579/BITS.csv',frame.to_csv(index=False),check)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    export(cli.parse_args().check)
