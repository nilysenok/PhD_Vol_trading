"""Repeated entries actually executed outside H and closed under the same book."""
from read4 import load,np,table,a,sys


def show(n):
    fields = ['main_reasons','rights','main_fills','main_held','main_orders','main_G','main_C','main_P']
    x=load(n,fields=fields)
    old=load(190,fields=fields)['D']
    for k,item in old.items():
        np.testing.assert_array_equal(x['D'][k],item)
    dates = a.read_dates()
    ref=x['H']['rights']
    rows=[]
    for k in 'ABCEF':
        b=x[k]
        other=b['rights']&~ref
        trades=b['main_fills']
        open_extra=(trades>0)&other
        reason=b['main_reasons'][-len(dates):]
        for h in ('h1','h2'):
            m=a.rubrics(dates)[h]
            ix=np.flatnonzero(m.repeat(9))+len(ref)-9*len(m)
            repeated=ended=0
            for t,j in zip(*np.where(open_extra[ix])):
                u=ix[t]
                repeated+=int((trades[:u,j]<0).any())
                ended+=int((trades[u:,j]<0).any())
            rows.append([k,h,int((reason[m]==1).sum()),int((reason[m]==2).sum()),
                int((reason[m]==3).sum()),int(open_extra[ix].sum()),repeated,ended,
                len(set(dates[m][open_extra[ix].reshape(-1,9,17).any((1,2))].astype('datetime64[M]')))])
    print(table(['Книга','Часть','Снятия','Мимо','Назначений','Покупки вне H','Повторы','Закрыты',
                 'Месяцы покупки'],rows))


if __name__=='__main__':
    show(int(sys.argv[1]))
