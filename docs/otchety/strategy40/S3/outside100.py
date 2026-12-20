import numpy as np
from mixed import a,BASE


def report(attempt):
    folder = BASE/'100'/attempt
    with np.load(folder/'A.npz') as z:
        due = z['paid_all']
        known = z['paid_known']
        far = ~np.lib.stride_tricks.sliding_window_view(due>0,6,axis=0).any(2)[-1765:]
        print('Начислений по бумаго-дням с прогревом',int((due>0).sum()),
              'с подтверждённой частью',int((known>0).sum()),
              'с неполным подтверждением',int((due-known>1e-12).sum()))
    def net(key):
        with np.load(folder/(key+'.npz')) as z:
            return 100/17*(z['main_G']-z['main_C'])[-1765:]
    dates = a.read_dates()
    print()
    print('| Вариант | Вдали к К0 | Вдали к К1 | Вдали к X2 | В целом к X2 |')
    print('|---|---|---|---|---|')
    for k in 'ABC':
        rows = []
        for ref,exclude in [('K0',True),('K1',True),(k+'2',True),(k+'2',False)]:
            v = net(k)-net(ref)
            if exclude:
                v *= far
            rows.append(' / '.join(f'{v[b].sum():+.3f}' for b in
                        [dates<np.datetime64('2019-01-01'),dates>=np.datetime64('2019-01-01')]))
        print('|',k,'|',' | '.join(rows),'|')


if __name__=='__main__':
    import sys
    report(sys.argv[1])
