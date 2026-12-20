"""Count distinct first places behind publication dates, separate from economic coverage."""
from unittest.mock import patch
import sys
import numpy as np
from flow3 import setup as base,series,s,dated148
from daily3 import frame,view


def count(d,marks,first):
    out = {}
    ix = np.flatnonzero(d['row'])
    starts = np.full(len(d['row']),-1)
    for t in ix:
        a = frame(d,t).price
        b = view(d,t).price
        assert list(a)==b
        if b:
            starts[t] = b[0]
    for k,m in marks.items():
        out[k] = {}
        for h,scope in zip(('h1','h2'),(first,~first)):
            days = ix[m[ix]&scope&(ix!=ix[0])]
            others = ix[scope]
            out[k][h] = dict(events=len(days),months=len(set(d['month'][days])),
                first=len(set(starts[days])-{-1}),unavailable=int((starts[days]<0).sum()),
                longest_gap=int(np.diff(np.r_[others[0]-1,days,others[-1]+1]).max()-1))
    return out


def setup(stack):
    base(stack)
    old = series.calc
    memo = {}
    def ranked(n,f,g):
        value = dated148.rank(n,f,g)
        d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,
                 month=g['month'][::9],fresh=f.fresh)
        memo.update(count(d,value[1],f.ds[f.row].year.to_numpy()<=2018))
        return value
    def wrapped(*args):
        return dict(old(*args),sponsors=memo)
    stack.enter_context(patch.object(dated148.r,'rank',ranked))
    stack.enter_context(patch.object(series,'calc',wrapped))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
