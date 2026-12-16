from summarize import summary,HERE,sys,json
import subprocess
n=int(sys.argv[1])
d=HERE/f'R{n}'
summary(n)
r=json.loads((d/'result.json').read_text())
assert len(r)==3
for name in ['CIKLY','ZHURNAL','PEREDACHA']:
    path=HERE.parent/(name+'.md')
    tag=f'Т-012 · {n} ·'
    if tag not in path.read_text():
        with path.open('a') as h:
            keep=', '.join(k for k,v in r.items() if not v['fail']) or 'нет'
            h.write(f'\n{tag} [разбор](t012/R{n}/after.md), [проверка](t012/peer/{n}.json). '
                    f'Три опыта разработки. Прошли фильтры — {keep}. Открытий 0.\n')
