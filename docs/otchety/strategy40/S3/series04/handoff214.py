"""Audit every completed empty-seat assignment between consecutive H publications."""
from read4 import load,np,a,table,sys


def inspect(n):
    fields=['main_fills','main_orders','main_P','main_C','main_G','main_reasons','ranking',
            'main_held','rights']
    x=load(n,fields=fields)
    for k in fields:
        if k in x['H']:
            np.testing.assert_array_equal(x['D'][k],x['H'][k])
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
        counts=np.zeros((len(dates),6),int)
        for t,z in zip(events[1:-1],events[2:]):
            a1=set(np.flatnonzero(base[t-1]))
            a2=set(np.flatnonzero(base[t]))
            pair=set(np.flatnonzero(held[9*t-1]))
            eligible=(len(a1)==len(a2)==3 and len(pair)==2 and a1&a2==pair and
                      set(np.flatnonzero(rights[t-1]))==a1)
            assert eligible==bool((seen[t]==1).any())
            if not eligible:
                continue
            u,=a1-a2
            v,=a2-a1
            assert seen[t,u]==1 and seen[t,v]==2
            switches=np.flatnonzero(rights[t:z,v])+t
            step=switches[0] if len(switches) else z
            assert step==z or (k=='D' or seen[step,v]==3)
            assert not rights[t:step,v].any() and rights[step:z,v].all()
            assert not (fills[9*step:9*z,u]>0).any()
            assert not (fills[9*t:9*step,v]>0).any()
            uf=fills[9*t:9*z,u]
            vf=fills[9*t:9*z,v]
            counts[t-off]=[1,step<z,(uf>0).sum(),(uf<0).sum(),(vf>0).sum(),step-t]
        assert counts[:,0].sum()==(seen==1).sum()
        if k!='D':
            assert counts[:,1].sum()==(seen==3).sum()
        for h in ('h1','h2'):
            rows.append([k,h,*counts[a.rubrics(dates)[h]].sum(0)])
    print(table(['Книга','Часть начала','Замены','Выдано V','Куплено U','Продано U',
                 'Куплено V','Дней ожидания'],rows))


if __name__=='__main__':
    inspect(int(sys.argv[1]))
