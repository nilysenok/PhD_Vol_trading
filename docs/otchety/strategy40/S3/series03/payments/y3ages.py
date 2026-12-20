"""Full ledger versus partial information, and early exits before 27 closes."""
from y2cuts import read,detail,table,np
from yinspect import matrix,a


def check():
    detail(3)
    with read(3,'A') as z:
        np.testing.assert_array_equal(z['signal_weight'],z['main_weight'])
        t = z['trades']
        actual = t[t[:,4]==0,:4]
        known = z['signal_trades']
        np.testing.assert_array_equal(known[:,:3],actual[:,:3])
        diff = actual[:,3]-known[:,3]
        assert (diff>=-1.e-10).all()
        print(f'\nУ A {len(known)} закрытых сделок. В {int((diff>1.e-10).sum())} случаях '
              f'полное начисление больше, чем доступное для признака. '
              f'Суммарная разница {diff.sum():.5f} п. п.')
    valid = matrix.observations(a.read_dates())
    rows = []
    for k in ('B','J'):
        with read(3,k) as z:
            t = z['trades']
            skip = np.array([valid[int(i):int(j),int(col)].sum()<27 for col,i,j,*_ in t])
            rows.append([k,len(t),skip.sum(),int(t[skip,4].sum()),round(t[skip,3].sum(),5),
                         round(t[~skip,3].sum(),5)])
    print()
    print(table(['Книга','Входы','Раньше 27','Из них край','Вклад ранних','Прочие'],rows))


if __name__=='__main__':
    check()
