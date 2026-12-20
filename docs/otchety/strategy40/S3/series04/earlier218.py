"""Confirm priority, inventory and the one-session exception to the H opening gate."""
from read4 import load,np,a,table,sys


def inspect(n):
    fields=['rights','main_fills','main_orders','main_P','main_C','main_G','main_held']
    cases=['main','entry','exit','both']
    x=load(n,fields=fields+[case+'_'+f for case in cases for f in
        ('blocked','rights','reasons','held','fills','orders')])
    dates=a.read_dates()
    ref=load(190,fields=fields)['D']
    for k in fields:
        np.testing.assert_array_equal(x['D'][k],ref[k])
    rows=[]
    for key in 'ABCDEF':
        b=x[key]
        for case in cases if key in 'ABC' else ['main']:
            def get(k):
                return b[case+'_'+k]
            block,why,rights,orders,fills=map(get,['blocked','reasons','rights','orders','fills'])
            outer=~x['H']['rights']
            np.testing.assert_array_equal(block,outer&(why!=8).repeat(9,axis=0))
            assert not (fills[block]>0).any() and not (orders[block]>0).any()
            if key=='D':
                continue
            assert not (why[1:]==8)[why[:-1]==8].any()
            for day,j in np.argwhere(why==5):
                t=9*day
                assert (fills[t-9:t,j]<0).any() and outer[t-1,j] and rights[t-1,j]
            assignment=(why==7)|(why==8)
            assert not (assignment.any(1)&~(why==5).any(1)).any()
            assert rights[assignment.repeat(9,axis=0)].all()
            buys=(fills>0).reshape(-1,9,17).sum(1)
            outside=(fills>0)&outer
            assert not (outside&~(why==8).repeat(9,axis=0)).any()
            for h in ('h1','h2'):
                m=a.rubrics(dates)[h]
                flags=why[-len(m):][m]
                deals=buys[-len(m):][m]
                rows.append([key,case,h,*(int((flags==q).sum()) for q in (1,2,5,7,8)),
                    deals[flags==7].sum(),deals[flags==8].sum()])
    print(table(['Книга','Срок','Часть','В очередь','Исключено по условию','Продажи',
                 'Выдачи в H','Вне H','Покупки в день выдачи H','Покупки вне H'],rows))


if __name__=='__main__':
    inspect(int(sys.argv[1]))
