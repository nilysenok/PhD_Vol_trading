"""Measure cancellations against the matched conditional-intent control."""
import json
import sys
from unittest.mock import patch
import numpy as np
import s3audit as audit
from s3audit import a,BASE,table

ordinary = audit.assess


def assess(n,attempt):
    verdict,files = ordinary(n,attempt)
    folder = BASE/str(n)/attempt
    a.require(n==119,'round')
    dates = a.read_dates()
    published = json.loads(files[f'out{n}.json'])
    with np.load(folder/'H.npz') as ref:
        events = ref['events']
        intents = len(events)
        cancellations = events[events[:,4]==1]
        baseline = {k:ref['main_'+k][-len(dates):] for k in ('P','G','C')}
        right = ref['main_rights']
        for u,i,j,t,cancel in events:
            a.require(right[u,j] and not ref['main_signal'][u:t,j].any(),'wait')
            a.require(not ref['main_orders'][u:t,j].any(),'conditional')
    rows = []
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            extra = z['main_rights'] & ~right
            np.testing.assert_array_equal(right.sum(1),z['main_rights'].sum(1))
            np.testing.assert_array_equal(events,z['events'])
            changed = 0
            for u,i,j,t,_ in cancellations:
                if not z['main_rights'][t,j]:
                    changed += 1
            buys = extra & (z['main_fills']>0)
            trades = z['trades']
            added = trades[extra[trades[:,1].astype(int),trades[:,0].astype(int)]]
            a.require(len(added)==buys.sum(),'fill links')
            exposure = z['main_P'][-len(dates):]
            fee = z['main_C'][-len(dates):]
            diff = (z['main_G'][-len(dates):]-fee)-(baseline['G']-baseline['C'])
            affected = ((np.abs(exposure-baseline['P'])>a.TOL)|(np.abs(fee-baseline['C'])>a.TOL)
                        |(np.abs(diff)>a.TOL))
            coverage = []
            enough = len(cancellations)>0
            for part in ('h1','h2'):
                m = a.rubrics(dates)[part]
                months = np.unique(dates[m][affected[m].any(1)].astype('datetime64[M]'))
                issuers = affected[m].any(0).sum()
                coverage.append(f'{len(months)}/{issuers}')
                enough &= len(months)>=12 and issuers>=3
            miss = published['candidates'][key]['insufficient']
            rows.append([key,'REJECT' if enough and not miss else 'INSUFFICIENT',
                         intents,len(cancellations),changed,int(buys.sum()),int((added[:,4]==0).sum()),
                         round(added[:,3].sum(),3),*coverage])
    status = 'REJECT' if any(r[1]=='REJECT' for r in rows) else 'INSUFFICIENT'
    for name in (f'VERIFY{n}.md',f'REPORT{n}.md'):
        files[name] = files[name].replace('· '+verdict,'· '+status,1).replace('s3audit.py','compare119.py')
        files[name] = files[name].replace('Идея | Исход |','Идея | По общей книге |')
        files[name] += '\n'+table(['Идея','Итог','Проверок','Отмен','Замен','Покупок','Закрыто','Итог покупок',
                                    'К H 2015–18','К H 2019–21'],rows)+'\n'
        files[name] += ('\nУчтены все проверенные условные поручения, для которых в месяце была '
                        'следующая сессия для решения. По дополнительному праву сверены покупки и закрытия. '
                        'Последние два столбца дают число затронутых месяцев и бумаг относительно H. '
                        'Требуются 12 и 3 соответственно в каждой части.\n')
    return status,files


if __name__=='__main__':
    with patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
