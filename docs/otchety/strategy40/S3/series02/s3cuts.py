"""Reconcile each entry against the control, including all incomplete reductions."""
import json
import sys
import numpy as np
from s3audit import a,BASE,HERE,table


def detail(n):
    events = list(map(json.loads,(HERE/f'log{n}.jsonl').read_text().splitlines()))
    path = BASE/str(n)/events[0]['attempt']
    a.require(events==list(map(json.loads,(path/'journal.jsonl').read_text().splitlines())),'logs')
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    rows = []
    for key in ('K1','A','B','C','H','G','J','F'):
        if key not in pins:
            continue
        file = path/(key+'.npz')
        a.require(a.digest(file)==pins[key],key)
        with np.load(file) as z:
            if key=='K1':
                control = z['trades']
                continue
            t = z['trades']
            np.testing.assert_array_equal(t[:,[0,1,2,4]],control[:,[0,1,2,4]])
            w = z['main_weight']
            idx = np.array([w[int(i):int(b),int(j)].min()<1 for j,i,b,*_ in t])
            stays = np.array([w[int(b)-1,int(j)]<1 for j,i,b,*_ in t])
            diff = t[:,3]-control[:,3]
            rows.append([key,len(t),idx.sum(),stays.sum(),(stays&(t[:,4]>0)).sum(),
                         *[round(v,3) for v in (
                             np.minimum(t[stays,3],0).sum(),np.maximum(t[stays,3],0).sum(),
                             diff[stays].sum(),diff[~stays].sum(),diff[diff>0].sum(),diff[diff<0].sum())]])
    print(table(['Книга','Входы','Неполный вес','В конце меньше','Из них край','Минусы','Плюсы',
                 'К К1 меньше','К К1 полный','Все улучшения','Все потери'],rows))


if __name__=='__main__':
    detail(int(sys.argv[1]))
