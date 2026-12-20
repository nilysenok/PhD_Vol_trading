"""Cross-check daily rights, actual occupancy and normalization on the same capital."""
from read4 import load,np,table,a,sys


def occupancy(n,refs='DEF,DEF,DEF'):
    books=load(n,fields=['rights','main_held','main_P','main_fills','gross','fee'])
    days=a.read_dates()
    rows=[]
    for h in ('h1','h2'):
        mask=a.rubrics(days)[h]
        cells=mask.repeat(9)
        values={}
        pairs=[]
        for key,b in books.items():
            rights=b['rights'][-len(cells):][cells][::9].sum(1)
            held=b['main_held'][-len(cells):][cells]
            count=held.sum(1)
            before=np.zeros_like(b['main_held'],bool)
            before[1:]=b['main_held'][:-1]
            flow=b['main_held'].astype(int)-before.astype(int)
            np.testing.assert_array_equal(flow,b['main_fills'])
            assert rights.max()<=3 and count.max()<=3
            cap=b['main_P'][-len(mask):][mask].sum()/17
            pnl=100*(b['gross'][mask]-b['fee'][mask]).sum()
            values[key]=(cap,pnl)
            rows.append([key,h,*np.bincount(rights,minlength=4),*np.bincount(count,minlength=4),
                         round(cap,3),round(pnl,4)])
        for k,r in zip('ABC',refs.split(',')):
            cap,pnl=values[k]
            for j in ('K0','K1','H',*r):
                scale,ref=values[j]
                match=None if min(cap,scale)==0 else round((pnl/cap-ref/scale)*min(cap,scale),4)
                pairs.append([k,j,h,round(pnl-ref,4),match])
        print(table(['Идея','Пара','Часть','Разность','На меньшей загрузке'],pairs))
        print()
    print('Права по дням, позиции после открытий по девяти общим меткам, включая перенос состояния при пропуске. Капитал в эквивалентных днях по штатной доле P.')
    print()
    print(table(['Книга','Часть','П0','П1','П2','П3','Ч0','Ч1','Ч2','Ч3','Капитал','Чистая'],rows))


if __name__=='__main__':
    occupancy(int(sys.argv[1]),*sys.argv[2:])
