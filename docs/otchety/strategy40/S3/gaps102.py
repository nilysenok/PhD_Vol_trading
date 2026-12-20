import numpy as np
from mixed import a,BASE


def report(attempt):
    folder = BASE/'102'/attempt
    dates = a.read_dates()
    with np.load(folder/'K1.npz') as z:
        state = z['state']
        t = z['valid']
        use = t&z['rights']
        hours = z['hours']
    i = np.arange(len(t))[:,None]
    last = np.maximum.accumulate(np.where(t,i,-1),axis=0)
    prev = np.vstack((last[:1],last[:-1]))
    elapsed = hours[:,None]-hours[prev]
    gap = i-prev-1
    events = [t&(elapsed>=96),t&(elapsed>=72),t&(gap>0),t&(gap>0)&(gap<3)&(elapsed<72)]
    print('На разработке по всем бумагам число возобновлений при расстоянии ≥96 ч, ≥72 ч, '
          'пропуске в сетке и коротком пропуске соответственно',*[int(v[-1765*9:].sum()) for v in events])
    print()
    print('| Вариант | Месяцы с отличием | Бумаги | Закрытия |')
    print('|---|---|---|---|')
    for s in 'ABC':
        with np.load(folder/(s+'.npz')) as z:
            changed = ((z['state']!=state)&use)[-1765*9:].reshape(-1,9,17)
        first = dates<np.datetime64('2019-01-01')
        months = dates.astype('datetime64[M]')
        def row(mask):
            u = changed[mask]
            return len(np.unique(months[mask][u.any((1,2))])),u.any((0,1)).sum(),u.sum()
        print('|',s,'|',' | '.join(f'{x} / {y}' for x,y in zip(row(first),row(~first))),'|')


if __name__=='__main__':
    import sys
    report(sys.argv[1])
