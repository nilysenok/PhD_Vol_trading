"""Count actual carried seats, paired changes and displacement of reference holdings."""
from diagnose import a, BASE, HALVES
import numpy as np


def report():
    folder = BASE/'85/01'
    dates = a.read_dates()
    month = dates.astype('datetime64[M]')
    first = np.repeat(np.r_[True,month[1:]!=month[:-1]],9)
    first[np.arange(len(first))%9!=0] = False
    start = -len(first)
    with np.load(folder/'K1.npz') as z:
        ref = z['main_held'][start:]
        g = z['main_G'][-len(dates):]
        c = z['main_C'][-len(dates):]
        p = z['main_P'][-len(dates):]
    print('| Вариант | Пар при выборе B | Удержано на границе | Продано по утрате права C | '
          'Баро-места К1 вне позиции при занятых трёх | Разность новых и утраченных дней при двойной плате |')
    print('|---|---|---|---|---|---|')
    for k in ('A','B','C','H'):
        with np.load(folder/(k+'.npz')) as z:
            held = z['main_held'][start:]
            ext = z['main_extension'][start:]
            carried = (held[first]&ext[first]).sum()
            missing = (ref&~held&(held.sum(1)==3)[:,None]).sum()
            sales = z['main_forced'][start:]&(z['main_fills'][start:]<0)
            q = z['main_P'][-len(dates):]
            net = (z['main_G']-2*z['main_C'])[-len(dates):]
            d = np.where((q>0)&(p==0),net,np.where((p>0)&(q==0),2*c-g,0))
            pair = [a.PP*d[a.rubrics(dates)[label]].sum() for label in HALVES]
            print('|',k,'|',int(z['main_pairs']),'|',carried,'|',sales.sum(),'|',missing,
                  '|',' / '.join(f'{v:+.3f}' for v in pair),'|')


if __name__=='__main__':
    report()
