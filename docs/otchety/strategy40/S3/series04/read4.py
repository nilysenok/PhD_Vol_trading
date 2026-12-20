"""Signed comparison to 148C, controls, exposures and observed trade timing."""
import sys
import json
import numpy as np
from unittest.mock import patch
from flow4 import flow3
from audit4 import HERE,a,BASE,table
import s3trades,s3pairs131,s3detail


def load(n,folder=HERE,fields=None):
    log = (folder/f'log{n}.jsonl').read_text()
    events = [json.loads(v) for v in log.splitlines()]
    path = BASE/str(n)/events[0]['attempt']
    assert log==(path/'journal.jsonl').read_text() and events[-1]['event']=='COMPLETE'
    assert events[-1]['result']==a.digest(folder/f'out{n}.json')
    out = {}
    for u in events:
        if u['event']!='PAIR_AGREES':
            continue
        key = u['name']
        src = path/(key+'.npz')
        assert a.digest(src)==u['output']
        with np.load(src) as z:
            out[key] = {k:z[k] for k in (fields or z.files) if k in z.files}
    return out


def describe(n,refs='D,E,F'):
    columns = ['main_'+k for k in ('P','G','C','orders','fills','held')]
    x = load(n,fields=columns+['rights','ranking','gross','fee'])
    c = load(148,flow3.S2,columns+['rights','ranking'])['C']
    for k,v in c.items():
        np.testing.assert_array_equal(x['H'][k],v)
    days = a.read_dates()
    rows = []
    for key,ref in zip('ABC',refs.split(',')):
        for t in (key,'H',ref):
            b = x[t]
            rights = b['rights'][::9][-len(days):]
            change = (rights!=np.vstack((np.zeros((1,17),bool),rights[:-1]))).any(1)
            assert not (change&~b['ranking']).any()
            for h in ('h1','h2'):
                m = a.rubrics(days)[h]
                diff = np.zeros_like(rights[m])
                for field in ('main_P','main_C','main_G'):
                    diff |= np.abs((b[field]-x[key][field])[-len(m):][m])>1e-12
                net = 100*((x[key]['gross']-x[key]['fee'])-(b['gross']-b['fee']))[m]
                buys = b['main_fills'][-9*len(m):][m.repeat(9)]
                rows.append([key,h,t,b['ranking'][m].sum(),change[m].sum(),
                    (~rights[m].any(1)).sum(),(buys>0).sum(),
                    len(set(days[m][diff.any(1)].astype('datetime64[M]'))),diff.any(0).sum(),
                    round(net.sum(),4),round(net.min(),4),round(net.max(),4)])
    print(table(['Идея','Часть','Книга','Пересмотров','Смен','Дней без прав','Покупок',
                 'Разных месяцев','Имён','Разность к книге','Худший день','Лучший день'],rows))
    for module,func,args in ((s3trades,s3trades.difference,()),(s3pairs131,s3pairs131.pairs,(refs,)),
                             (s3detail,s3detail.detail,())):
        with patch.object(module,'HERE',HERE):
            print()
            print(func(n,*args))


if __name__=='__main__':
    describe(int(sys.argv[1]),*sys.argv[2:])
