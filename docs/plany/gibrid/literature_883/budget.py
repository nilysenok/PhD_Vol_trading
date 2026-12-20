"""Сценарии для опубликованных вкладов. Нет доступа к панелям и оценивания моделей."""
import csv
from hashlib import sha256
from io import StringIO
from math import isclose, fsum
from pathlib import Path
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '7bb97c2370d3d00e6b27d9e3d8898bcb862dfdd9'
HASHES = {
    'tasks': '6665ba0b262ba78caf0ed0566a70a854dd7e5202926f37740667ef3301f7bd5e',
    'ledger': 'a83dacb827f107d519fdcc9b623e3231dcb4ed86531d41bf6e255e3fb8f448e8',
    'diagnostics': '5a6295195e65fd697a6297fc555e63e104696d959aee938dca63aa2f808200f7',
}
FIELDS = ('delta', 'low', 'middle', 'tail')
GROUPS = ((844, 883), (844, 873), (874, 883))


def records(table):
    name = f'series_844_883/results/{table}.csv'
    raw = subprocess.check_output(['git', 'show', f'{COMMIT}:./{name}'], cwd=ROOT)
    if sha256(raw).hexdigest() != HASHES[table]:
        raise ValueError('Изменился исходник')
    return csv.DictReader(StringIO(raw.decode()))


def load():
    rows = {}
    for item in records('diagnostics'):
        key = tuple(int(item[k]) for k in ('block', 'h', 'round'))
        d, low, middle, tail = values = tuple(float(item[k]) for k in FIELDS)
        if key in rows or not isclose(d, low+middle+tail, rel_tol=0, abs_tol=1e-12):
            raise ValueError(key)
        rows[key] = values
    if set(rows) != {(y, h, r) for y in (2016, 2018) for h in (1, 5, 22) for r in range(844, 884)}:
        raise ValueError('Неполная сетка')
    return rows


def cost(row, beta):
    d, low, _, tail = row
    if tail <= 0 or low >= 0:
        raise ValueError('Сценарий требует экономии снизу и ущерба сверху')
    return max(0., d-beta*low)/tail


def pairs(rows):
    names, warm = {}, {}
    for item in records('tasks'):
        key = tuple(int(item[k]) for k in ('block', 'h', 'round'))
        values = names.setdefault(key, {})
        if item['ticker'] in values:
            raise ValueError(key)
        values[item['ticker']] = float(item['delta'])
    for item in records('ledger'):
        year = {'full': 2016, 'T2019': 2018}[item['branch']]
        key = year, int(item['h']), int(item['round'])
        if 'Q' in item['block']:
            values = warm.setdefault(key, {})
            if item['block'] in values:
                raise ValueError(key)
            values[item['block']] = float(item['delta'])
        elif int(item['block']) != year or abs(float(item['delta'])-rows[key][0]) > 1e-12:
            raise ValueError(key)
    if set(rows) != set(names) or set(warm) != set(rows):
        raise ValueError('Разные сетки')
    for key in rows:
        expected = {f'{y}Q{q}' for y in range(2015, key[0]) for q in range(1, 5)}
        if (len(names[key]) != 17 or set(warm[key]) != expected or
                abs(fsum(names[key].values())/17-rows[key][0]) > 1e-12):
            raise ValueError(key)
    print()
    print('## Парная проверка общей и чужой истории')
    print()
    print('| Изменение | Год | h | Δ пары | Бумаги −/0/+ | Медиана | Без трёх лучших | Кварталы −/0/+ | Среднее кварталов |')
    print('|---|---|---|---:|---|---:|---:|---|---:|')
    for old, new in ((875, 877), (877, 882)):
        for y in (2016, 2018):
            for h in (1, 5, 22):
                a, b = (y, h, old), (y, h, new)
                def differences(data):
                    if data[a].keys() != data[b].keys():
                        raise ValueError((a, b))
                    return sorted(data[b][i]-data[a][i] for i in data[a])
                def counts(v):
                    return '/'.join(map(str, (sum(t < -1e-10 for t in v),
                                              sum(abs(t) <= 1e-10 for t in v),
                                              sum(t > 1e-10 for t in v))))
                v, w = differences(names), differences(warm)
                print(f'| {old} → {new} | {y} | {h} | {fsum(v)/17:+.6f} | {counts(v)} | '
                      f'{median(v):+.6f} | {fsum(v[3:])/17:+.6f} | {counts(w)} | {fsum(w)/len(w):+.6f} |')


def main():
    rows = load()
    print('## Цена исправления ошибок')
    print()
    print('| Год | Круги | h | Δ | Низ | Середина | Верх | α₀ | α₂₅ | α₅₀ | Медиана α₂₅ | >100% при β=25% |')
    print('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for year in (2016, 2018):
        for start, end in GROUPS:
            for h in (1, 5, 22):
                group = [rows[year, h, r] for r in range(start, end+1)]
                average = [fsum(v)/len(group) for v in zip(*group)]
                per_rule = [cost(v, .25) for v in group if v[1] < 0 < v[3]]
                targets = [cost(average, b) for b in (0, .25, .5)] + [median(per_rule)]
                data = [year, f'{start}–{end}', h, *(f'{x:+.6f}' for x in average),
                        *(f'{x:.1%}' for x in targets), f'{sum(x>1 for x in per_rule)}/{len(per_rule)}']
                print('| ' + ' | '.join(map(str, data)) + ' |')

    print()
    print('## Вклад исключения своей бумаги')
    print()
    print('| Год | h | 875 | 877 | 882 | 882 − 877 | Низ | Середина | Верх |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for year in (2016, 2018):
        for h in (1, 5, 22):
            p, all_names, others = (rows[year, h, k] for k in (875, 877, 882))
            diff = [u-v for u, v in zip(others, all_names)]
            if not isclose(diff[0], fsum(diff[1:]), rel_tol=0, abs_tol=2e-12):
                raise ValueError('Разложение разности')
            values = [p[0], all_names[0], others[0], *diff]
            print(f'| {year} | {h} | ' + ' | '.join(f'{x:+.6f}' for x in values) + ' |')
    pairs(rows)


if __name__ == '__main__':
    main()
