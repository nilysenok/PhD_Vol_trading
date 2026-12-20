"""Remove matched purchases entirely with no reutilization of the released capital."""
import numpy as np
from panel70 import demand
import cash70
import peer_cash70


def alternative(g,x,source,ledger,key):
    held = x['held'].copy()
    pairs = []
    for t,j in zip(*np.where(source>=0)):
        i = source[t,j]
        same = np.flatnonzero(g['month'][t:]!=g['month'][t])
        end = t+same[0] if len(same) else len(held)
        sales = np.where(x['fills'][t:end,i]<0)[0]
        purchases = np.where(x['fills'][t:end,j]>0)[0]
        sold = t+sales[0] if len(sales) else -1
        bought = t+purchases[0] if len(purchases) else -1
        stop,net,edge = -1,0.,0
        if bought>=0:
            demand(t<=sold<bought,'sell before buying')
            if key=='B':
                demand(bought//9>=sold//9+2,'full day in cash')
            subset = ledger[(ledger[:,0]==j)&(ledger[:,1]==bought)]
            demand(len(subset)==1,'purchase link')
            stop,net,edge = subset[0,2:]
            held[bought:int(stop),j] = False
        pairs.append((t,i,j,sold,bought,stop,net,edge))
    rows = np.array(pairs).reshape(-1,8)
    args = (g['o'],g['c'],g['div'],held)
    a = cash70.account(*args)
    b = peer_cash70.daily(*args)
    for k in a:
        np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-12)
    pnl = (a['G']-a['C']).mean(1)
    demand(abs(pnl.sum()*100+rows[:,6].sum()-ledger[:,3].sum())<1e-8,'cash reconciliation')
    return dict(cash_net=pnl,cycles=rows)


def coverage(z,dates):
    rows = z['cycles']
    n = len(dates)
    active = rows[(rows[:,4]>=0)&(rows[:,7]==0)]
    plan = dates[(active[:,0]//9).astype(int)-144]
    stats = []
    for h in (False,True):
        take = (plan>=np.datetime64('2019-01-01'))==h
        num = len(np.unique(plan[take].astype('datetime64[M]')))
        stocks = len(np.unique(active[take,2]))
        stats.append((num,stocks,int(take.sum())))
    return stats


def report():
    from diagnose import a, BASE, HALVES
    dates = a.read_dates()
    print('| Вариант | Пар | Покупок | На краю | Месяцы / бумаги / завершено | К кешу по частям |')
    print('|---|---|---|---|---|---|')
    for key in 'ABC':
        with np.load(BASE/'86/01'/(key+'.npz')) as z:
            rows = z['cycles']
            assert len(rows)==int(z['main_pairs'])
            d = z['gross']-z['fee']-z['cash_net'][-len(dates):]
            assert abs(100*d.sum()-rows[:,6].sum())<1e-8
            money = [100*d[a.rubrics(dates)[label]].sum() for label in HALVES]
            names = ['/'.join(map(str,row)) for row in coverage(z,dates)]
            print('|',key,'|',len(rows),'|',int((rows[:,4]>=0).sum()),'|',int(rows[:,7].sum()),
                  '|',' и '.join(names),'|',' / '.join(f'{v:+.3f}' for v in money),'|')


if __name__=='__main__':
    report()
