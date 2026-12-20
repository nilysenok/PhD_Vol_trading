"""Append one independently reconciled development report. No input bar access."""
import csv
import json
import sys
from pathlib import Path

from k12dev import HERE, NAMES, TEMP, sha

HEADER = 'round,plan_sha256,decision,report,report_sha256,verification,verification_sha256'
LABELS = {'base':'База', 'b7':'7 б.п.', 'b12':'12 б.п.', 'late':'Позже', 'half':'Половина',
          'joint':'Совместно', 'm50':'50 млн', 'm100':'100 млн', 'part25':'25%', 'high':'Оборот по H',
          'lot10':'Шаг ×10'}


def row(*values):
    return '| ' + ' | '.join(str(x) for x in values) + ' |'


def table(headers, rows):
    return '\n'.join([row(*headers), row(*(['---']*len(headers))), *(row(*r) for r in rows)])


def pair(x):
    return ' / '.join(f'{v:+.4f}' for v in x)


def reporting(d, note):
    number = d['number']
    scenarios = d['scenarios']
    arms = scenarios['base']['arms']
    tests = scenarios['base']['tests']
    a = sorted(arms)
    card = f'CARD{number}v2' if number in (58,72) else f'CARD{number}'
    text = [f"# С2 · {number} · {d['decision']}", note.strip(),
            f"[Карточка]({card}.md) · [Протокол](PROTOCOL.md) · [Сверка](VERIFY{number}.md). "
            "Разработка 27.03.2015–30.12.2021, 1 709 дат. Условные цены и объёмы.",
            '## Результаты после расходов',
            table(['Книга','Шарп','Год, %','Просадка бумаг, %','Плюсовые дни, %','Просадка портфеля, %',
                   'Экспозиция, %','ФДР, % год.','Шарп √252','Шарп по σ excess'],
                  [[k, *(f'{arms[k][f]:.4f}' if arms[k][f] is not None else '—' for f in
                         ('sharpe','annual_pct','drawdown_pct','positive_pct','portfolio_dd_pct',
                          'exposure_pct','free_annual_pct','sharp252','excess_sd_sharpe'))] for k in a]),
            table(['Книга','Вал., ₽','Сдвиг, ₽','Комиссия, ₽','Чист., ₽','Оборот ×',
                   'Половины, б.п./день','Без 3 лучших'],
                  [[k, *(f'{arms[k][f]:.2f}' for f in ('gross','impact','fee','net','turnover')),
                    pair(arms[k]['halves']), f"{arms[k]['without_top3']:+.4f}"] for k in a]),
            '## Чистые разности в б.п. общего капитала в день',
            'Разности даны без сдвига. Границы и p относятся к тестируемой статистике со сдвигом. '
            'Указаны значения до поправки и после Холма для трёх проверок этого круга.',
            table(['Пара','Сдвиг','Весь период','Половины','Низ 95% при 10 / 21 / 42','p при 21','Холм',
                   'Без 3 лучших','Не прошли'],
                  [[k+'−'+r, shift, f"{t['bp_day']:+.4f}", pair(t['halves']),
                    pair([t['blocks'][str(i)]['lb'] for i in (10,21,42)]),
                    f"{t['blocks']['21']['p']:.5f}",f"{t['adjusted']:.5f}", f"{t['without_top3']:+.4f}",
                    ', '.join(f for f, ok in t['checks'].items() if not ok) or '—']
                   for k,r,shift in d['pairs'] for t in (tests[k],)]),
            table(['Пара','Общие входы','Только слева / справа','Различий по половинам',
                   'Номиналы различны','Вклад общих','Без одной бумаги, мин / макс'],
                  [[k+'−'+r,t['common']['n'],f"{t['left_only']} / {t['right_only']}",
                    ' / '.join(map(str,t['different'])),t['nominal_diff'],f"{t['common_bp_day']:+.4f}",
                    pair([min(t['omit_one'].values()),max(t['omit_one'].values())])]
                   for k,r,_ in d['pairs'] for t in (tests[k],)]),
            '## Покрытие и цена исполнения',
            'Доля покупки от полного резерва для заявок и от доступного лимита. Перегрузка — превышение '
            'предела участия по факту на входе / выходе. Поздно — исполнение после крайнего срока.',
            table(['Книга','События','Заявки','Входы','По половинам','Имён','Дней','Простой','Вместе',
                   'Доли, %','Перегрузка','Поздно'],
                  [[k,m['potential'],m['orders'],c['n'],f"{c['first']} / {c['second']}",c['names'],c['dates'],
                    m['idle_days'],m['common_days'],f"{100*m['fill_requested']:.2f} / {100*m['fill_limit']:.2f}",
                    f"{m['over_buy']} / {m['over_sell']}",m['missed_deadline']]
                   for k in a for m in (arms[k],) for c in (m['coverage'],)]),
            table(['Книга','Решения и исполнения','Худшие дни (б.п., число бумаг)'],
                  [[k, ', '.join(f'{key} {cnt}' for key,cnt in arms[k]['status'].items()),
                    ', '.join(f'{day} ({v:+.2f}, {n})' for day,v,n in arms[k]['worst'])] for k in a]),
            '### Сценарии, б.п. за день, справа разности по половинам',
            table(['Условия',*a,'ΔA','ΔB','ΔC'],
                  [[LABELS[s],*(f"{v['arms'][k]['bp_day']:+.4f}" for k in a),
                    *(pair(v['tests'][k]['halves']) for k in 'ABC')] for s in LABELS for v in (scenarios[s],)])]
    if number>=98:
        text.extend(['### Даты активности исторического контроля С2',
          'Доход со ставкой дан в процентах за год. Денежные вклады относятся только к торговле на 10 млн ₽. '
          'Контроль BI03 восстановлен отдельно. Даты его активности не участвуют в приказах.',
          table(['Книга','Со ставкой, %','Вместе, дат','Свои ₽','BI03 ₽','Отдельно, дат','Свои отдельно ₽',
                 'Только BI03 ₽','Обе пусты'],
                [[k,f"{arms[k]['annual_pct']+arms[k]['free_annual_pct']:.4f}",v['dates'],
                  f"{v['net']:.2f}",f"{v['bi']:.2f}",v['additional'],f"{v['outside']:.2f}",
                  f"{v['bi_only']:.2f}",v['empty']] for k,v in sorted(d['attribution'].items())])])
    if number == 58:
        text.append('Вторичный контраст B−A по половинам ' + pair(scenarios['base']['B_A']['halves']) + '.')
    for section, label, keys in [('years','Год',arms['A']['years']), ('stocks','Бумага',NAMES)]:
        text.extend([f'### {label}, чистый вклад и разницы, ₽',
                     table([label,*a,'ΔA','ΔB','ΔC'], [[i,*(f"{m[section][i]:+.2f}" for m in
                           [*(arms[k] for k in a),*(tests[k] for k in 'ABC')])] for i in keys])])
    return '\n\n'.join(text)+'\n'


def publish(name, audit, note, folder=HERE, first=58):
    s, v = TEMP/name/'summary.json', TEMP/audit/'audit.json'
    d, verify = json.loads(s.read_text()), json.loads(v.read_text())
    assert verify['summary'] == sha(s) and verify['source'] == name
    journal = [json.loads(x) for x in (folder/'journal.jsonl').read_text().splitlines()]
    for key, file in [(name,s),(audit,v)]:
        start, end = [r for r in journal if r['id']==key]
        assert start['state']=='START' and end['state']=='COMPLETE'
        assert end['output'][file.name]==sha(file)
        assert start['code']['PLAN.csv']==sha(folder/'PLAN.csv')
    n = d['number']
    report = folder / f'REPORT{n}.md'
    proof = folder / f'VERIFY{n}.md'
    index = folder/'RESULTS.csv'
    rows = list(csv.DictReader(index.open())) if index.exists() else []
    assert n == len(rows)+first and note.strip() and not report.exists() and not proof.exists()
    evidence = [f'# С2 · Проверка {n}',
                f"В [журнале](journal.jsonl) расчёт {name} и проверка {audit} завершены. "
                f"Сверено {verify['comparisons']} показателей, наибольшая абсолютная ошибка "
                f"{verify['max_error']:.3g}. Денежный результат каждой строки совпал до копейки.",
                'Проверены все записанные события и нули по сохранённым признакам. '
                'Отдельный счёт [audit.py](audit.py) применяет рациональные числа вместо Decimal, '
                'собирает очередь выхода по массиву событий, считает метрики через pandas, '
                'проверяет блочные интервалы прямой суммой циклических блоков. Общие допущения '
                'и источник K12 ограничивают независимость. Повторный расчёт не создаёт новой выборки.',
                table(['Сценарий', *sorted(d['spec'])], [[LABELS[k], *[f"{a} / {b} / {c}" for key in
                      sorted(d['spec']) for a,b,c in [v0[key]]]] for k,v0 in verify['totals'].items()]),
                ('В ячейках события / активные бумаго-дни / итого в копейках. Перенос даёт два дня.'
                 if n==76 else 'В ячейках события / исполнения / итого в копейках.')+
                ' Локальные файлы под data/run/strategy40/S2.',
                f"SHA-256 {name}/summary.json `{sha(s)}` и {audit}/audit.json `{sha(v)}`.",
                f"Воспроизведение из S2 на версии кода из журнала с новыми именами каталогов "
                f"`python3 -B experiment.py {n} rerun{n}`, затем `python3 -B audit.py rerun{n} check{n}`. "
                "Перед новым просмотром требуется действующий допуск только к разработке."]
    if first in (98,138,178,218):
        runner=folder.name+'.runner'
        if first==138:
            evidence[4]='В ячейках события / активные бумаго-дни / итого в копейках. Перенос даёт два дня. Локальные файлы под data/run/strategy40/S2.'
        evidence[2]=evidence[2].replace('](audit.py)','](../audit.py)')
        evidence[-1]=(f"Из каталога S2 на версии кода из журнала с новыми именами каталогов "
                      f"`python3 -B -m {runner} run {n} repeat{n}`, "
                      f"затем `python3 -B -m {runner} audit {n} repeat{n} verify{n}`. "
                      f"Отдельная сверка событий в [verify.py](verify.py). "
                      f"Календарь BI03 calendar02a SHA-256 `{d['reference_sha']}`. "
                      "Допуск только к разработке.")
    if first in (178,218):
        evidence[2]=evidence[2].replace('[audit.py](../audit.py)','[verify.py](verify.py)')
        evidence[4]='В ячейках события / активные бумаго-дни / итого в копейках. Все даты от покупки до продажи включены. Локальные файлы под data/run/strategy40/S2.'
    if 159<=n<=177:
        evidence[-1]=evidence[-1].replace('[verify.py](verify.py)','[verify_orders.py](verify_orders.py)')
    report.write_text(reporting(d,note))
    proof.write_text('\n\n'.join(evidence)+'\n')
    with index.open('a') as f:
        if not rows:
            print(HEADER,file=f)
        print(n-first+1, sha(folder/'PLAN.csv'),d['decision'],report.name,sha(report),proof.name,sha(proof),
              file=f,sep=',')


if __name__ == '__main__':
    publish(sys.argv[1],sys.argv[2],sys.stdin.read())
