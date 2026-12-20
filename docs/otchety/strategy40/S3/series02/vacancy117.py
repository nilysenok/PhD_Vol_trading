"""Verify the vacancy dates and the realized reserve entries independently of the models."""
import sys
from unittest.mock import patch
import numpy as np
import s3audit as audit
from s3audit import a,BASE,table

ordinary = audit.assess


def assess(n,attempt):
    verdict,files = ordinary(n,attempt)
    folder = BASE/str(n)/attempt
    a.require(n==117,'trial')
    original = BASE/'88/01/H.npz'
    a.require(a.digest(original)=='1511cf72151374880abc27d9cf7fd1eac1b90bd823bec5d2154232e382b3235d','H88')
    with np.load(original) as h,np.load(folder/'H.npz') as replay:
        for i in ('held','fills','orders','P','G','C','E','M'):
            np.testing.assert_array_equal(h['main_'+i],replay['main_'+i])
        vacancy = h['spare'].any(1)
    dates = a.read_dates()
    months = np.repeat(dates.astype('datetime64[M]'),9)
    offset = len(vacancy)-len(months)
    allowed = months[vacancy[offset:]]
    rows = []
    for key in 'ABCH':
        with np.load(folder/(key+'.npz')) as z:
            rights = z['original_right']
            spare = z['spare']
            a.require(not spare[~vacancy].any() and not (spare&rights).any(),'vacancy')
            a.require(spare.sum(1).max()<=1 and (rights|spare).sum(1).max()<=3,'reserve')
            trades = z['trades']
            buys = spare&(z['main_fills']>0)
            a.require(not ((z['main_fills']>0)&~(spare|rights)).any(),'entry')
            a.require(not buys[:offset].any(),'warmup')
            te = trades[spare[trades[:,1].astype(int),trades[:,0].astype(int)]]
            a.require(len(te)==buys.sum(),'executed')
            em = months[te[:,1].astype(int)-offset]
            dates_ = months[spare[offset:].any(1)]
            coverage = []
            for part in (False,True):
                take = lambda v: (v>=np.datetime64('2019-01'))==part
                coverage.append('/'.join(map(str,(len(set(allowed[take(allowed)])),
                    len(set(dates_[take(dates_)])),take(em).sum(),((te[:,4]==0)&take(em)).sum()))))
            rows.append([key,*coverage,int(te[:,4].sum()),round(te[:,3].sum(),4)])
            if key!='H' and not all((em<np.datetime64('2019-01')).any() if not part else
                                    (em>=np.datetime64('2019-01')).any() for part in (False,True)):
                a.require(f'| {key} | INSUFFICIENT' in files[f'VERIFY{n}.md'],'power')
    for name in (f'VERIFY{n}.md',f'REPORT{n}.md'):
        files[name] = files[name].replace('s3audit.py','vacancy117.py')
        files[name] += '\n'+table(['Книга','2015–18','2019–21','Край','Вклад входов'],rows)+'\n'
        files[name] += ('\nВ колонках частей даны месяцы вакансии, месяцы с назначением, число '
                        'покупок в резервной роли и завершённых из них на всём доступном отрезке. '
                        'Часть по дате покупки. Сверены входы и совпадение H с контролем 88.\n')
    return verdict,files


if __name__=='__main__':
    with patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
