import numpy as np
from diagnose import a, BASE


def report(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    print('| Вариант | Равный риск к К1 | Ограничение риска и загрузки к К1 |')
    print('|---|---|---|')
    def read(key):
        with np.load(folder/(key+'.npz')) as z:
            return z['gross']-z['fee'],z['main_P'][-len(dates):].mean(1)
    x,e = read('K1')
    for key in 'ABC':
        y,f = read(key)
        pairs = []
        for mask in (dates<np.datetime64('2019-01-01'),dates>=np.datetime64('2019-01-01')):
            scales = np.array([x[mask].std(ddof=1),y[mask].std(ddof=1)])
            expos = np.array([e[mask].sum(),f[mask].sum()])
            r = scales.min()/scales
            z = np.minimum(r,expos.min()/expos)
            pairs.append([100*(factor[1]*y[mask].sum()-factor[0]*x[mask].sum()) for factor in (r,z)])
        print('|',key,'|',' | '.join(' / '.join(f'{v:+.3f}' for v in column) for column in zip(*pairs)),'|')


if __name__=='__main__':
    report(90,'01')
