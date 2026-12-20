"""Count requests and confirmations using the signed dynamic books."""
from read3 import load,table
import numpy as np
import sys


def audit(n):
    fields = ['main_reasons','rights','main_fills','main_orders','ranking']+[
        k+'_'+s for k in ('main','entry','exit','both') for s in ('rights','events','reasons')]
    x = load(n,fields=fields)
    rows = []
    for k in 'ABCDEF':
        b = x[k]
        team = b['rights'][::9]
        assert np.array_equal(b['main_rights'],b['rights'])
        assert np.array_equal(b['main_events'][-len(b['ranking']):],b['ranking'])
        for label in ('main','entry','exit','both'):
            if label+'_rights' in b:
                crew = b[label+'_rights'][::9]
                assert crew.sum(1).max()<=3
                assert not ((crew[1:]!=crew[:-1]).any(1)&~b[label+'_events'][1:]).any()
        counts = b['main_reasons']
        result = ', '.join(f'{v} → {(counts==v).sum()}' for v in np.unique(counts) if v)
        shifted = ', '.join(str((team!=b[label+'_rights'][::9]).sum()) for label in
                            ('entry','exit','both') if label+'_rights' in b)
        skipped = (b['main_orders']>0).sum()-(b['main_fills']>0).sum()
        rows.append([k,result or '—',int((counts!=0).any(0).sum()),int(skipped),shifted or '—'])
    print(table(['Книга','Код → случаев','Имён','Заявок без покупки','Изменения прав при сдвигах'],rows))


if __name__=='__main__':
    audit(int(sys.argv[1]))
