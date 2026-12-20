"""Charge inside the return period of the returning issuer only."""
import numpy as np
from read3 import load,table


def costs():
    x = load(159,fields=['main_C','ranking','rights','main_fills'])
    h = x['H']
    n = len(h['ranking'])
    seats = {k:v['rights'][::9][-n:] for k,v in x.items()}
    rows = []
    for key,ref in zip('ABC','DEF'):
        mask = seats['H']&~seats[ref]
        changed = seats['H']&~seats[key]
        assert not (changed&~mask).any()
        events = h['ranking'][:,None]
        starts = mask&events
        diff = changed&events
        row = [key,int(starts.sum()),int(diff.sum()),int(changed.any(0).sum()),int(changed.sum())]
        for k in ('H',key,ref):
            b = x[k]
            purchases = int((b['main_fills'][-9*n:][mask.repeat(9,axis=0)]>0).sum())
            row.extend([purchases,round(100*b['main_C'][-n:][mask].sum()/17,5)])
        rows.append(row)
    print(table(['Идея','Возвраты','Задержаны','Бумаги','Дней по именам','Входы H','Плата H',
                 'Входы','Плата','Входы пары','Плата пары'],rows))


if __name__=='__main__':
    costs()
