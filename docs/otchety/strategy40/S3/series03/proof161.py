"""Measure the gap between grant dates and actual fills, without reading a source bar."""
import numpy as np
from read3 import load,table


def explain():
    keys = ['rights','ranking','main_fills','main_orders','main_protection']
    x = load(161,fields=keys+[k+'_rights' for k in ('main','entry','exit','both')])
    rows = []
    for key in 'ABCDE':
        b = x[key]
        marks = b['main_protection']
        team = b['rights'][::9]
        assert np.array_equal(team,b['main_rights'][::9])
        h = x['H']['rights'][::9]
        previous = np.vstack([np.zeros((1,17),bool),team[:-1]])
        assert not (marks&(~previous|~team)).any()
        granted = team&~previous
        fills = b['main_fills']
        buys = (fills>0).reshape(-1,9,17).any(1)
        if key=='A':
            meetings = np.where(b['ranking'])[0]+len(team)-len(b['ranking'])
            for t,u in zip(meetings,meetings[1:]):
                assert (buys[t:u].any(0)[marks[u]]).all()
        opens = (b['main_orders']>0).sum()
        skipped = int(opens-(fills>0).sum())
        changes = int((marks^x['D']['main_protection']).sum())
        altered = [int((b[k+'_rights'][::9]!=team).sum()) for k in ('entry','exit','both')
                   if k+'_rights' in b]
        rows.append([key,int(granted.sum()),int(marks.sum()),int((marks&~h).sum()),changes,
                     int((fills<0).sum()),skipped,', '.join(map(str,altered)) or '—'])
    print(table(['Книга','Назначений','Защит','Вне H','Защит иначе чем D',
                 'Полных сделок','Заявок без покупки','Изменения прав при сдвигах'],rows))


if __name__=='__main__':
    explain()
