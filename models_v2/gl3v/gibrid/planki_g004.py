"""Сводка опубликованных оценок. Не выбирает модель по раскрытым годам."""
import argparse
import csv
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'docs/plany/gibrid'
KEYS = [(s, h) for s in ('full', 'T2019') for h in (1, 5, 22)]
GOAL = (.292, .469, .678, .207, .293, .310)
BEST = (.359757280, .625507042, .801045774, .267570013, .371057232, .396869753)


def flags(values, p, advantage):
    if len(values) != 6 or len(p) != 3 or len(advantage) != 3:
        raise ValueError('Неполный набор оценок')
    if not all(isfinite(x) and x >= 0 for x in values) or not all(0 <= x <= 1 for x in p):
        raise ValueError('Недопустимая потеря или вероятность')
    hits = sum(x <= y for x, y in zip(values, GOAL))
    return dict(
        beats_best=sum(x < y for x, y in zip(values, BEST)),
        targets=hits,
        level0=all(x < y for x, y in zip(values, BEST)),
        level1=all(x <= y for x, y in zip(values[:3], (.300, .600, .700))),
        level2=max(p) < .01 and all(isfinite(d) and d > 0 for d in advantage),
        level3=hits == 6,
    )


def read(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def indexed(rows, rule, expected):
    pairs = [((r['period'], int(r['h'])), r) for r in rows if r['pravilo'] == rule
             and (r['period'], int(r['h'])) in expected]
    if len(pairs) != len(expected) or set(dict(pairs)) != set(expected):
        raise ValueError(f'Пропуск или повтор в {rule}')
    return [dict(pairs)[k] for k in expected]


def summary(n):
    directory = ROOT / f'krug_{n}'
    scores = read(directory / 'REZ.csv')
    if not scores or 'diagnostic_only' in scores[0]:
        raise ValueError('Нет прогнозов')
    dm = [r for r in read(directory / 'DM_BENCHMARKS.csv') if r['benchmark'] == 'harj']
    for rule in sorted({r['pravilo'] for r in scores}):
        rows = indexed(scores, rule, KEYS)
        tests = indexed(dm, rule, KEYS[:3])
        result = flags([float(r['m17']) for r in rows], [float(r['p2']) for r in tests],
                       [float(r['mean_d']) for r in tests])
        yield dict(round=n, rule=rule, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--daily', action='store_true', help='Отдельная сводка кругов 60–62')
    args = parser.parse_args()
    nums = (60, 61, 62) if args.daily else (*range(36, 54), 55, 56)
    rows = [r for n in nums for r in summary(n)]
    path = ROOT / ('PLANKI_60_62.csv' if args.daily else 'PLANKI_G004.csv')
    if args.check:
        if read(path) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError('Сводка планок расходится с таблицами')
    else:
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), 'вариантов проверено')


if __name__ == '__main__':
    main()
