"""Append links after peer verification without modifying historical analyses."""
from accept import HERE
import sys
import json

n=int(sys.argv[1])
d=HERE/f'R{n}'
assert (d/'after.md').exists() and (HERE/f'peer/{n}.json').exists()
result=json.loads((d/'result.json').read_text())
eligible=[x for x,v in result.items() if not v['fail']]
tag=f'Т-011 · {n} ·'
for name in ['CIKLY','ZHURNAL','PEREDACHA']:
    path=HERE.parent/(name+'.md')
    if tag in path.read_text(): continue
    with path.open('a') as h:
        h.write(f'\n{tag} [разбор и карта](t011/R{n}/after.md). Три опыта TRAIN, '
                f'накоплено {3*(n-50)}. Допуск {", ".join(eligible) or "отсутствует"}. '
                f'Открытий за круг 0. Сверка [вторым кодом](t011/peer/{n}.json).\n')
