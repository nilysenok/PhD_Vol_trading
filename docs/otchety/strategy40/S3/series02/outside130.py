"""Audit actual dividend carry, timing of recognition, and distance to events."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def verify():
    events = list(map(json.loads,(HERE/'log130.jsonl').read_text().splitlines()))
    path = BASE/'130'/'01'
    a.require(events==list(map(json.loads,(path/'journal.jsonl').read_text().splitlines())),'logs')
    a.require(events[-1]['event']=='COMPLETE','complete')
    z = {}
    for step in events:
        if step['event']=='PAIR_AGREES':
            k = step['name']
            source = path/(k+'.npz')
            a.require(a.digest(source)==step['output'],k)
            z[k] = np.load(source)
    raw = z['A']['main_paid']
    known = z['A']['main_known']
    a.require(np.all((known>=0)&(known<=raw+1e-12)),'payout range')
    flags = (raw>0).reshape(-1,9,17).any(1)
    near = np.lib.stride_tricks.sliding_window_view(flags,6,axis=0).any(2)[-1765:]
    dates = a.read_dates()
    print('Событий с прогревом',np.sum(raw>0),'из них с известной частью',np.sum(known>0))
    def profit(k):
        return a.PP*(z[k]['main_G']-z[k]['main_C'])[-1765:]
    rows = []
    for key,ref in [('A','H'),('B','G'),('C','K1')]:
        for label in ('main','entry','exit','both'):
            x = z[key]
            h = x[label+'_held']
            after = h.copy()
            after[:-1] &= h[1:] | ((np.arange(len(h)-1)%9==8)[:,None])
            expected = known*np.roll(h,1,axis=0)*after*(key!='C')
            a.equal(expected,x[label+'_used'],'entitlement')
            a.equal(known,x[label+'_known'],'known')
            a.equal(raw,x[label+'_paid'],'events')
        for q in ('h1','h2'):
            ix = a.rubrics(dates)[q]
            day = z[key]['main_used'].reshape(-1,9,17).sum(1)[-1765:][ix]
            diff = (profit(key)-profit(ref))[ix]
            changed = abs(diff)>1e-10
            far = [round(((profit(key)-profit(base))*~near)[ix].sum(),4) for base in ('K0','K1',ref)]
            rows.append([key,ref,q,(day>0).sum(),changed.sum(),changed.any(0).sum(),
                         round(diff.sum(),4),*far])
    print()
    print(table(['Идея','Пара','Часть','Переносы D','Различий по деньгам','Имён',
                 'Всего к паре','Вдали к К0','Вдали к К1','Вдали к паре'],rows))


if __name__=='__main__':
    verify()
