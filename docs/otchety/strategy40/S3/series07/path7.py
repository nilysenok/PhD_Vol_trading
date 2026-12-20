"""Match first buys in a common signal episode, including actual order delays."""
import sys
import numpy as np
from tables7 import load,table


def partition(b):
    k = b['state']
    starts = k & ~np.vstack((np.zeros((1,17),bool),k[:-1]))
    serial = starts.cumsum(0)
    primary,repeat = {},[]
    seen = set()
    for j,t,u,v,edge in sorted(b['trades'].tolist()):
        t,j = int(t),int(j)
        assert b['main_fills'][t,j]==1 and (t,j) not in seen
        seen.add((t,j))
        valid = [s for s in (t-2,t-1) if s>=0 and b['main_orders'][s,j]==1
                 and s+1+int(s%9!=8)==t]
        assert len(valid)==1 and k[valid[0],j]
        key = (j,int(serial[valid[0],j]))
        if key in primary:
            repeat.append(v)
        else:
            primary[key] = (t,v)
    assert len(seen)==(b['main_fills']==1).sum()
    assert abs(sum(v for _,v in primary.values())+sum(repeat)-b['trades'][:,3].sum())<1.e-8
    return primary,repeat


def compare(x,h):
    np.testing.assert_array_equal(x['state'],h['state'])
    p,r = partition(x)
    q,s = partition(h)
    changes = []
    for order in (-1,0,1):
        choices = [p[t][1]-q[t][1] for t in p.keys()&q.keys() if np.sign(p[t][0]-q[t][0])==order]
        changes.extend([len(choices),sum(choices)])
    for entries in ([p[t][1] for t in p.keys()-q.keys()],[q[t][1] for t in q.keys()-p.keys()],r,s):
        changes.extend([len(entries),sum(entries)])
    diff = sum(changes[1:8:2])-changes[9]+changes[11]-changes[13]
    assert abs(diff-(x['trades'][:,3].sum()-h['trades'][:,3].sum()))<1e-8
    return [k if i%2==0 else round(k,3) for i,k in enumerate(changes)]


def show(n):
    z = load(n,fields=['state','main_orders','main_fills','trades','main_reasons'])
    rows = [[k,*compare(b,z['H'])] for k,b in z.items() if k in tuple('ABCDEFGIJ')]
    print(table(['Имя','Раньше','Δ','Вместе','Δ','Позже','Δ','Новые','Сумма','Упущено',
                 'Сумма H','Повторы','Сумма','Повторы H','Сумма H'],rows))
    print()
    print('Первые покупки на непрерывном k по состоянию в час торгового приказа. '
          'Изменение денег по общим первым входам включает и иной срок выхода. '
          'Для остальных групп показаны суммы самих сделок с их знаком, включая остаток на краю.')


if __name__=='__main__':
    show(int(sys.argv[1]))
