"""Read-only validation of published evidence for the 40-round cycle."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import hashlib
import io
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
STRATEGIES = ('S2', 'S3', 'S5', 'S6')
PLAN = 'round,question,A,B,C,control,refute,history'
RESULT = 'round,plan_sha256,decision,report,report_sha256,verification,verification_sha256'
GOAL = 'strategy,version,window,sharpe,annual_pct,dd_pct,positive_pct,report,report_sha256'
# Sharpe, annual return, signed drawdown and share of profitable days.
TARGETS = {
    'S1': (2., 4.30, -6., 57.1),
    'S2': (1.98, 4.40, -4.8, 58.8),
    'S3': (.62, 16.40, -34.9, 51.6),
    'S4': (.92, 14.80, -28., 52.2),
    'S5': (1.28, 1.80, -1.9, 57.8),
    'S6': (2.06, 3.70, -4.7, 61.4),
}
WINDOWS = ('2022-01-03/2026-02-03', '2022-01-03/2025-12-31')
FROZEN = {'S1': 'BG11', 'S4': 'G50A-a2+dv'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, header):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == header.split(','), f'{path.name}: ожидается {header}')
        rows = list(reader)
    for i, row in enumerate(rows, 1):
        require(None not in row and all(v and v.strip() for v in row.values()),
                f'{path.name}, запись {i}: неполная строка')
        if 'round' in row:
            require(row['round'] == str(i), f'{path.name}, ожидается номер {i}')
    return rows


def evidence(folder, row, field):
    p = (folder / row[field]).resolve()
    require(folder.resolve() in p.parents and p.is_file() and p.stat().st_size,
            f'нет локального свидетельства {row[field]}')
    digest = sha(p)
    require(digest == row[field + '_sha256'], f'изменён файл {row[field]}')
    return digest


def strategy(folder):
    return folder.parent.name if re.fullmatch('series[0-9]+',folder.name) else folder.name


def analysis(folder):
    source = folder / 'ANALYSIS.md'
    content = source.read_text(encoding='utf-8')
    require(strategy(folder) in content and 'https://' in content and '.md' in content,
            'нужны стратегия, научные источники и ссылки на отчёты')
    if strategy(folder)!=folder.name:
        prev = int(folder.name[6:])-1
        ref = '../REVIEW.md' if prev==1 else f'../series{prev:02d}/REVIEW.md'
        require(ref in content, 'нет ссылки на разбор предыдущей серии '+ref)
    print(folder.name, 'анализ', sha(source)[:12])


def plan(folder):
    analysis(folder)
    path = folder / 'PLAN.csv'
    rows = table(path, PLAN)
    require(len(rows) == 40, f'{len(rows)}/40 кругов в плане')
    # Detect accidental repetition. Economic equivalence requires a human review.
    for fields in ('question', 'ABC'):
        keys = [fields] if fields == 'question' else list(fields)
        ideas = [' '.join(r[k].casefold().split()) for r in rows for k in keys]
        require(len(set(ideas)) == len(ideas), f'дубли в {fields}')
    print(folder.name, 'план 40/40', sha(path)[:12])


def verified_rows(folder, seen=None):
    plan(folder)
    path = folder / 'RESULTS.csv'
    rows = table(path, RESULT) if path.exists() else []
    digest = sha(folder / 'PLAN.csv')
    if seen is None:
        seen = set()
    for r in rows:
        require(r['plan_sha256'] == digest, f"план изменён после круга {r['round']}")
        require(r['decision'] in ('REJECT', 'ADVANCE', 'INSUFFICIENT'),
                f"незакрытый круг {r['round']}")
        for field in ('report', 'verification'):
            key = evidence(folder, r, field)
            require(key not in seen, f"повтор свидетельства в круге {r['round']}")
            seen.add(key)
    require(len(rows) <= 40, 'превышен размер серии')
    return rows


def status(folder, seen=None):
    rows = verified_rows(folder, seen)
    print(folder.name, f'{len(rows)}/40 завершённых кругов')
    if rows:
        counts = [sum(r['decision'] == k for r in rows) for k in ('REJECT', 'INSUFFICIENT', 'ADVANCE')]
        print(f"  Отказов {counts[0]}, недостаточно наблюдений {counts[1]}, "
              f"к следующей проверке {counts[2]}. Последний отчёт {rows[-1]['report']}")
    return len(rows)


def rounds(folder, seen=None):
    count = status(folder,seen)
    require(count == 40, f'{count}/40 завершённых кругов')
    print(folder.name, '40/40 пар отчётов')


def review_binding(folder):
    text = (folder / 'REVIEW.md').read_text(encoding='utf-8')
    require(sha(folder / 'RESULTS.csv') in text and 'ANALYSIS.md' in text,
            'нет привязки разбора к истории и полному реестру')


def review(folder, seen=None):
    rounds(folder,seen)
    review_binding(folder)
    print(folder.name, 'повторный разбор представлен')


def following(folder):
    later = sorted((p for p in folder.iterdir() if re.fullmatch('series[0-9]+',p.name)),
                   key=lambda p:int(p.name[6:]))
    for number, nxt in enumerate(later,2):
        require(nxt.name==f'series{number:02d}' and nxt.is_dir() and not nxt.is_symlink(),
                f'ожидается каталог series{number:02d}')
    return later


def series(folder, stage):
    """A strategy can start its next plan as soon as its own 40 reports are reviewed."""
    seen = set()
    current = folder
    for number, nxt in enumerate(following(folder),2):
        review(current,seen)
        current = nxt
        print(folder.name, 'серия', number)
    if stage in (analysis, plan):
        return stage(current)
    if (stage is status and current!=folder and not (current/'PLAN.csv').exists()
            and not (current/'RESULTS.csv').exists()):
        analysis(current)
        print(current.name, 'формируется план, 0/40 завершённых кругов')
        return 0
    return stage(current,seen)


def summary(folder):
    """Use only the verified reports in each series, without counting control or setup work."""
    chain = [folder,*following(folder)]
    seen,counts = set(),Counter()
    with redirect_stdout(io.StringIO()):
        for i,current in enumerate(chain,1):
            if (i==len(chain) and i>1 and not (current/'PLAN.csv').exists()
                    and not (current/'RESULTS.csv').exists()):
                analysis(current)
                rows = []
                break
            rows = verified_rows(current,seen)
            if i<len(chain):
                require(len(rows)==40, f'{current.name} не завершена')
                review_binding(current)
            counts.update(r['decision'] for r in rows)
    total = sum(counts.values())
    print(f"| {folder.name} | {len(chain)} | {len(rows)}/40 | {total} | "
          f"{counts['REJECT']} | {counts['INSUFFICIENT']} | {counts['ADVANCE']} |")
    return total


def goals(folder):
    require((folder/'GOALS.csv').is_file(),
            'пока нет GOALS.csv с подтверждёнными результатами шести версий на двух интервалах')
    rows = table(folder / 'GOALS.csv', GOAL)
    expected = {(s, w) for s in TARGETS for w in WINDOWS}
    versions = FROZEN.copy()
    passed = 0
    for row in rows:
        key = s, w = row['strategy'], row['window']
        require(key in expected, f'лишнее или повторное окно {key}')
        expected.remove(key)
        require(versions.setdefault(s, row['version']) == row['version'],
                f'{s}: другая версия или изменён контроль')
        evidence(folder, row, 'report')
        vals = [float(row[k]) for k in ('sharpe', 'annual_pct', 'dd_pct', 'positive_pct')]
        require(all(map(math.isfinite, vals)) and vals[2] <= 0 and 0 <= vals[3] <= 100,
                f'{key}: некорректное значение')
        hits = sum(x >= y for x, y in zip(vals, TARGETS[s]))
        print(s, w, row['version'], f'{hits}/4')
        passed += hits
    require(not expected, f'пропущено окон {len(expected)}')
    require(passed == 48, f'выполнено {passed}/48')
    print('48/48 порогов, требуется проверка методик и происхождения показателей')


def main():
    stages = {'status': status, 'summary': summary, 'analysis': analysis, 'plan': plan,
              'rounds': rounds, 'review': review, 'goals': goals}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=stages)
    args = parser.parse_args()
    failures = 0
    total = 0
    if args.stage=='summary':
        print('| Стратегия | Серия | В серии | Всего | Отказ | Мало данных | К следующей проверке |')
        print('|---|---:|---:|---:|---:|---:|---:|')
    folders = [ROOT] if args.stage == 'goals' else [ROOT / s for s in STRATEGIES]
    for folder in folders:
        try:
            if args.stage=='goals':
                goals(folder)
            elif args.stage=='summary':
                total += summary(folder)
            else:
                series(folder,stages[args.stage])
        except (ValueError, OSError, csv.Error) as exc:
            print(folder.name, 'НЕ ПОДТВЕРЖДЕНО', exc, file=sys.stderr)
            failures += 1
    if args.stage=='summary' and not failures:
        print(f'Подтверждено кругов за все новые серии — {total}.')
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
