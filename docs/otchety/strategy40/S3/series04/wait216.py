"""Audit allocation requests separately from refused or dropped exchange orders."""
from read4 import load,np,a,table,sys


def inspect(n):
    x=load(n,fields=['rights','ranking','main_reasons','main_fills','main_orders','main_held'])
    dates=a.read_dates()
    off=len(x['H']['rights'])//9-len(dates)
    base=x['H']['rights'][::9]
    events=np.r_[np.flatnonzero(x['H']['ranking'])+off,len(base)]
    rows=[]
    for k in 'ABCDEF':
        b=x[k]
        seen=b['main_reasons']
        held=b['main_held']
        rights=b['rights'][::9]
        fills=b['main_fills']
        counts=np.zeros((len(dates),10),int)
        marked=np.zeros_like(fills,bool)
        for start,end in zip(events[:-1],events[1:]):
            queue=set()
            for day in range(start,end):
                register=counts[day-off]
                t=day*9
                req=np.flatnonzero(seen[day]==1)
                if len(req):
                    assert held[t-1].sum()==3 and np.array_equal(held[t-1],base[day])
                    assert not queue.intersection(req) and not base[day,req].any()
                    queue.update(req)
                    register[0]=len(req)
                gone=np.flatnonzero(seen[day]==2)
                if not len(gone):
                    continue
                q,=gone
                assert not held[t-1,q] and (fills[t-9:t,q]<0).any()
                assert queue
                register[1:4]=[1,len(queue),(seen[day]==4).sum()]
                if not (seen[day]==3).any():
                    continue
                v,=np.flatnonzero(seen[day]==3)
                assert v in queue and rights[day:end,v].all() and not rights[day:end,q].any()
                buys=np.flatnonzero(fills[t:9*end,v]>0)+t
                marked[buys,v]=True
                sales=np.flatnonzero(fills[:,v]<0)
                exited=sum((sales>w).any() for w in buys)
                requests=(b['main_orders'][t:9*end,v]>0).sum()
                register[4:]=[1,requests,len(buys),requests-len(buys),exited,len(buys)-exited]
        np.testing.assert_array_equal(marked,(fills>0)&~x['H']['rights'])
        for h in ('h1','h2'):
            m=a.rubrics(dates)[h]
            rows.append([k,h,*counts[m].sum(0)])
    print(table(['Книга','Часть','Запрошено прав','Решений при продаже','В них заявок',
                 'Уступок C','Выдано','Приказов','Покупок','Без покупки','Продано','На краю'],rows))


if __name__=='__main__':
    inspect(int(sys.argv[1]))
