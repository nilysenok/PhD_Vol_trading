import numpy as np
from diagnose import a, BASE, HALVES


def report():
    dates = a.read_dates()
    first = np.r_[True,np.diff(dates.astype('datetime64[M]').astype(int))>0]
    folder = BASE/'84/01'
    with np.load(folder/'K1.npz') as z:
        mask = np.zeros_like(z['main_G'],bool)
        count = 0
        for j,i,b,value,edge in z['trades']:
            if not edge and int(b)//9-int(i)//9>20:
                mask[int(i)//9:int(b)//9+1,int(j)] = True
                count += 1
        print(f'Длинных закрытых сделок К1 — {count}.')
    with np.load(folder/'K0.npz') as z:
        base = z['main_G']-z['main_C']
    for k in 'ABC':
        with np.load(folder/(k+'.npz')) as z:
            delta = (z['main_G']-z['main_C']-base)*a.PP
            for desc,screen in (('без первых дней месяца',~first[:,None]),
                                ('вне длинных эпизодов',~mask[-len(dates):])):
                d = delta[-len(dates):]*screen
                pair = [d[a.rubrics(dates)[label]].sum() for label in HALVES]
                print(f'* {k} {desc} {pair[0]:+.3f} / {pair[1]:+.3f} п. п.')


if __name__=='__main__':
    report()
