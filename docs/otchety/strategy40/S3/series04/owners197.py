"""Count actual competing owners by eligibility, not subsequent rights or exits."""
from read4 import load,np,a,table


def show():
    x=load(197,fields=['main_reasons','rights','main_held','state'])
    dates=a.read_dates()
    rows=[]
    for k in 'ABCDEF':
        b=x[k]
        right=b['rights'][::9]
        start=x['H']['rights'][::9]
        alive=(b['main_held']&b['state'])[8::9]
        eligible=right[:-1]&start[:-1]&~start[1:]&alive[:-1]
        reason=b['main_reasons'][1:]
        np.testing.assert_array_equal(eligible,np.isin(reason,[1,3]))
        for h in ('h1','h2'):
            m=a.rubrics(dates)[h]
            group=eligible[-len(m):][m]
            turn=group.sum(1)
            protected=(reason[-len(m):][m]==3).sum(1)
            if k!='D':
                assert protected.max()<=1
            rows.append([k,h,(turn>0).sum(),(turn==2).sum(),(turn==3).sum(),
                         protected[turn==1].sum(),protected[turn>1].sum(),
                         len(set(dates[m][turn>1].astype('datetime64[M]')))])
    print(table(['Книга','Часть','Утра','Два','Три','Один защищён без пары',
                 'Защищено при споре','Месяцы спора'],rows))


if __name__=='__main__':
    show()
