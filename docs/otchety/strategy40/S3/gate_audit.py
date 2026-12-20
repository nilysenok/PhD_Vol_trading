"""Audit conditional entries before validating their daily attribution."""
from unittest.mock import patch
import sys
import json
import numpy as np
import mixed
from mixed import a,BASE
import matrix
import size_audit


def inspect(path,key,ledger,valid):
    with np.load(path) as z:
        if 'gate' in z:
            for label in ledger:
                a.require(not ((z[label+'_orders']>0)&~z['gate']).any(),'gate')
        if 'amount' in z:
            return size_audit.inspect(path,key,ledger,valid)
    return size_audit.original(path,key,ledger,valid)


def effects(n,attempt):
    folder = BASE/str(n)/attempt
    data = json.loads((folder/'result.json').read_text())
    m = data['market']
    print(f"Общие даты с IMOEX — {m['days']}. Индекс {m['index']:+.2f} п. п. Максимум за {m['strongest']}. "
          "Разности полной книги к ставке и индексу за общие даты. Последний столбец без процентов.")
    print()
    print('| Книга | К ставке | К индексу | К К0 без лучшего года рынка |')
    print('|---|---|---|---|')
    for k in ('K0','K1','A','B','C'):
        p = m[k]
        rest = '—'
        if k in 'ABC':
            v = data['candidates'][k]['controls']['K0']['omit_year_pp'][str(m['strongest'])]
            rest = f'{v:+.2f}'
        print(f"| {k} | {p['vs_cash']:+.2f} | {p['vs_index']:+.2f} | {rest} |")
    for k,records in data['ledger'].items():
        if k not in ('K0','K1','A','B','C'):
            print()
            print(f"Диагностика {k} за весь срок {records['main']['total_pp']:+.2f} п. п.")


if __name__=='__main__':
    n,attempt = int(sys.argv[1]),sys.argv[2]
    base_assess = mixed.assess
    def assess(i,j):
        verdict,files = base_assess(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('mixed.py','gate_audit.py')
        return verdict,files
    with patch.object(matrix,'inspect',inspect),patch.object(mixed,'assess',assess):
        mixed.main(n,attempt)
    effects(n,attempt)
