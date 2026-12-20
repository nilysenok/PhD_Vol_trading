import numpy as np
from diagnose import a, BASE
import sys


def report(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    with np.load(folder/'K1.npz') as z:
        ref = z['trades']
        a.equal(ref[:,3].sum(),100*(z['gross']-z['fee']).sum(),'reference')
    print('| Вариант и часть | Пропущено | Из них на краю | Упущено прибыли | Сэкономлено убытка | Позже вход | Полное совпадение владения К1 |')
    print('|---|---|---|---|---|---|---|')
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            held = z['main_held']
            for side in (False,True):
                miss,edge,profit,loss,late,full = 0,0,0.,0.,0,0
                for j,i,b,net,open_ in ref:
                    u = int(i)
                    if (dates[u//9-144]>=np.datetime64('2019-01-01'))!=side:
                        continue
                    active = held[u:int(b),int(j)]
                    if not active.any():
                        miss += 1
                        edge += int(open_)
                        profit += max(net,0)
                        loss += max(-net,0)
                    elif active.all():
                        full += 1
                    elif not active[0]:
                        late += 1
                    else:
                        raise ValueError('early exit needs separate attribution')
                print(f'| {key} {int(side)+1} | {miss} | {edge} | {profit:.3f} | {loss:.3f} | {late} | {full} |')


if __name__=='__main__':
    report(int(sys.argv[1]),sys.argv[2])
