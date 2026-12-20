"""Measure actual changes, including all single-sided delays, against signed originals."""
import numpy as np
import s3remedy as s
import json
import sys
from xverify import a,table

pairs = {1:('137B','142B','142C'),2:('144A','144B','144C'),3:('145B','146C','149B')}


def read(root,where,n,key):
    seq = [json.loads(v) for v in (where/f'log{n}.jsonl').read_text().splitlines()]
    folder = root/str(n)/seq[0]['attempt']
    assert s.log_entries(folder)==seq and seq[-1]['event']=='COMPLETE'
    src = folder/(key+'.npz')
    assert s.digest(src)==next(v['output'] for v in seq if v.get('name')==key)
    return np.load(src)


def compare(n):
    rows = []
    for key,old in zip('ABC',pairs[n]):
        with read(s.BASE,s.HERE,n,key) as now,read(s.s.ROOT,s.S2,int(old[:-1]),old[-1]) as prior:
            for tag in ('main','entry','exit','both'):
                def changed(k):
                    field = tag+'_'+k
                    return now[field]!=prior[field]
                def money(z,k):
                    return z[tag+'_'+k][-1765:]*100/17
                diff = money(now,'G')-money(prior,'G')-money(now,'C')+money(prior,'C')
                act = changed('weight')
                h1 = a.rubrics(a.read_dates())['h1']
                rows.append([old,'X'+str(n)+key,tag,changed('orders').sum(),changed('fills').sum(),
                             act.sum(),act.any(0).sum(),round(diff[h1].sum(),5),round(diff[~h1].sum(),5),
                             round(abs(diff).sum(),5)])
    print(table(['Исходная','Новая','Срок','Приказов','Исполнений','Часов по бумагам','Имён',
                 'До 2019','С 2019','Сумма модулей по дням и именам'],rows))


if __name__=='__main__':
    compare(int(sys.argv[1]))
