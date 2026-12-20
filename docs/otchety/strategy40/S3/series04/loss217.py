"""Distinguish expired opening instructions, cancellation at rollover and refused offers."""
from read4 import load,np,a,table,sys


def inspect(n):
    fields=['rights','main_fills','main_orders','main_P','main_C','main_G','main_held']
    cases=['main','entry','exit','both']
    x=load(n,fields=fields+[case+'_'+f for case in cases for f in
        ('expired','denied','rolled','rights','reasons','held','fills','orders')])
    dates=a.read_dates()
    ref=load(190,fields=fields)['D']
    for k in fields:
        np.testing.assert_array_equal(x['D'][k],x['H'][k])
        np.testing.assert_array_equal(x['F'][k],ref[k])
    rows=[]
    for key in 'ABCDEF':
        b=x[key]
        for case in cases if key in 'ABC' else ['main']:
            def get(k):
                return b[case+'_'+k]
            expired,denied,rolled,rights,why=[get(k) for k in ('expired','denied','rolled','rights','reasons')]
            assert not (rolled[np.arange(len(rolled))%9!=0]).any()
            assert not (rolled[1:]&~(rights[1:]!=rights[:-1]).any(1)[:,None]).any()
            assert not (expired&denied).any() and not (expired&rolled).any()
            assert not (get('fills')[expired|rolled|denied]>0).any()
            assert not (get('fills')[~x['H']['rights']]>0).any()
            orders=get('orders')>0
            filled=get('fills')>0
            assert orders.sum()>=filled.sum()+expired.sum()+rolled.sum()+denied.sum()
            for h in ('h1','h2'):
                m=a.rubrics(dates)[h]
                flags=why[-len(m):][m]
                def total(data):
                    return data[-9*len(m):][m.repeat(9)].sum()
                rows.append([key,case,h,total(orders),total(filled),total(expired),total(rolled&~rights),
                    total(rolled&rights),total(denied),*(int((flags==q).sum()) for q in range(1,7))])
    print(table(['Книга','Срок','Часть','Приказы','Покупки','Нет цены','Снято имя','Смена при сохранении',
                 'Полно','1','2','3','4','5','6'],rows))


if __name__=='__main__':
    inspect(int(sys.argv[1]))
