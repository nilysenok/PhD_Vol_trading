"""Дополнительные контроли на разработке, отдельно от открытий."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parents[3] / 'docs/plany/gibrid'


def register(first=552):
    if first not in (552,555,558,561,564,567,570,573,576,579,582,585,588):
        raise ValueError(first)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow('round branch block h k field value attempts openings source sha256'.split())
    items = [(i, 'loss') for i in range(first, first+3)]
    if first==552:
        items.append((552, 'q_norm'))
    if first==558:
        items.extend([(559,'run'),(560,'extra')])
    if first==561:
        items.append((563,'extra'))
    if first==567:
        items.extend([(568,'brier'),(568,'brier_t')])
    if first==570:
        items.extend([(572,'brier'),(572,'brier_t')])
    if first==573:
        items.extend([(574,'brier'),(574,'brier_t')])
    for i, field in items:
        src = ROOT / f'early_{i}' / {'loss':'unbounded.csv','q_norm':'ray.csv',
                         'brier':'calibration.csv','brier_t':'calibration.csv'}.get(field,field+'.csv')
        raw = src.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        expected = set()
        for branch, y in [('full', 2016), ('T2019', 2018)]:
            blocks = [str(y)]
            if field != 'q_norm':
                blocks += [f'{a}Q{q}' for a in range(2015, y) for q in range(1, 5)]
            expected.update(product([branch], blocks, [1, 5, 22],
                                    {'q_norm':[63],'run':[22],'extra':[5,63] if i==563 else [22,63]}.get(field,[5,22,63])))
        for row in csv.DictReader(io.StringIO(raw.decode())):
            branch = row['branch']
            if field in ('run','extra'):
                row[field]=row['loss']
            key = (branch, row.get('block', '2016' if branch == 'full' else '2018'),
                   int(row['h']), int(row.get('k', 63)))
            empty = field in ('brier','brier_t') and int(row['n'])==0 and row[field]==''
            if key not in expected or not (empty or math.isfinite(float(row[field]))):
                raise ValueError((src, key))
            expected.remove(key)
            writer.writerow([i, *key, field, row[field], 1, 0, src.relative_to(ROOT), digest])
        if expected:
            raise ValueError((src, expected))
    if first in (579,582):
        index = 580 if first==579 else 582
        src = ROOT/f'early_{index}/interaction.csv'
        raw = src.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        if [r['year'] for r in rows]!=['2016','2018']:
            raise ValueError('interaction years')
        for r,branch in zip(rows,['full','T2019']):
            if not math.isfinite(float(r['cross'])):
                raise ValueError('interaction term')
            writer.writerow([index,branch,r['year'],22,'','cross',r['cross'],1,0,
                             src.relative_to(ROOT),digest])
    return out.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--first',type=int,default=552,choices=(552,555,558,561,564,567,570,573,576,579,582,585,588))
    args = parser.parse_args()
    target = ROOT / f'g006/knowledge/EARLY_{args.first}_{args.first+2}.csv'
    content = register(args.first)
    if args.check:
        if target.read_bytes() != content.encode():
            raise ValueError(target)
    else:
        with target.open('x') as out:
            out.write(content)
    print(len(content.splitlines()) - 1, 'ранних контролей')
