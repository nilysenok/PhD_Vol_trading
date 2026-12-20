"""Descriptive audit of the frozen selector on all comparable DEV procedures."""
import hashlib
import json
import sys
import pandas as pd
from .contrast import HERE,SOURCE,old_paths,put

KEY=['round','branch','h']


def ledger(folder):
    receipt=json.loads((folder/'RECEIPT.json').read_text())
    assert receipt['completed'] and not receipt['final_admission']
    def read(name):
        p=folder/(name+'.csv')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['outputs'][p.name]
        return pd.read_csv(p,dtype={'block':str},float_precision='round_trip')
    allrows=read('ledger')
    d=read('decision').set_index(KEY).sort_index()
    small=allrows.block.str.contains('Q')
    q=allrows.loc[small,['round','branch','h','loss','gap','win']].copy()
    q['cost']=q.gap.clip(lower=0.)
    g=q.groupby(KEY)
    outer=allrows.loc[~small].set_index(KEY).sort_index()
    assert d.index.equals(outer.index) and (d.quarters==g.win.sum()).all()
    assert (d.total==g.win.size()).all() and (outer.win==d.outer).all()
    d['need']=4*d.quarters>=3*d.total
    d['wide']=d.breadth>=9
    d['yearwide']=d.wide&(d.outer==1)
    assert ((d.yearwide&d.need)==d.passed).all()
    d['quality']=-outer.loss
    d['mean']=-g.loss.mean()
    d['losses']=-g.cost.mean()
    d['worst']=-g.gap.max()
    return d.reset_index()


def main(write):
    frame=pd.concat([ledger(path) for path in [*old_paths(),SOURCE/'result',HERE/'result']])
    assert len(frame)==7848 and not frame.duplicated(KEY).any()
    assert set(frame['round'])==set(range(844,2154))-{2148,2150}
    out=[]
    for h,g in frame.groupby('h'):
        both=g.groupby('round').passed.sum().eq(2).sum()
        for branch,d in g.groupby('branch'):
            assert len(d)==1308
            rank=d[['quality','quarters','mean','losses','worst','breadth']].rank().corr()
            out.append(dict(h=h,branch=branch,n=len(d),both=both,
                            **{k:d[k].sum() for k in ('need','outer','wide','yearwide','passed')},
                            **{k+'_vs_year':rank.at[k,'quality'] for k in ('quarters','mean','losses','worst')},
                            quarters_vs_width=rank.at['quarters','breadth']))
    s=pd.DataFrame(out)
    put('selection',s,write)
    print(s.round(4).to_string(index=False))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    main(bool(sys.argv[1:]))
