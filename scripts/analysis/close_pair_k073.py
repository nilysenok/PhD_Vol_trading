"""Independent audit of saved K-071 outputs; never opens market data.

Run from the repository root. No imports from the research engine.
Generates a compact report, portfolio inputs and a hashed manifest.
"""
import csv
import hashlib
import io
import json
import math
import statistics
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'docs/plany/kontr/pravila'
PREFIX = 'PARA_BG11_BI03_'
KEYS = ['sharpe_izbytochnyj', 'dohodnost_pct', 'prosadka_pct', 'pribylnyh_pct']
GOALS = {'S1': [2, 4.3, 6, 57.1], 'S2': [1.98, 4.4, 4.8, 58.8]}
PERIODS = ['osnovnoj', '2022_2025']
checks = []
inputs = {}


def load(name):
    raw = (P / name).read_bytes()
    inputs[name] = hashlib.sha256(raw).hexdigest()
    return list(csv.DictReader(io.StringIO(raw.decode())))


def check(ok, label):
    if not ok:
        raise ValueError(label)
    checks.append(label)


def near(a, b, label):
    check(math.isfinite(a) and abs(a - float(b)) < 2e-7, label)


def table(rows):
    check(all(len(x) <= 60 for x in rows), 'table width <=60')
    return '\n```\n' + '\n'.join(rows) + '\n```\n'


def span(a, b):
    return ((date.fromisoformat(b) - date.fromisoformat(a)).days + 1) / 365.25


def metrics(rows, sid, years):
    total = [float(r[sid]) for r in rows]
    excess = [float(r[sid + '_izb']) for r in rows]
    ret = sum(float(r[sid + '_torg']) for r in rows) * 100 / years
    sh = statistics.mean(excess) * math.sqrt(len(rows) / years) / statistics.stdev(total)
    return sh, ret


def audit_status(row):
    gaps = []
    failed = []
    for sid, goals in GOALS.items():
        for key, goal in zip(KEYS, goals):
            value = float(row[sid + '_' + key])
            gap = (value / goal - 1) if key == 'prosadka_pct' else (1 - value / goal)
            gaps.append(max(0, gap))
            if gap > 1e-9:
                failed.append(sid + '_' + key)
    near(max(gaps) * 100, row['mera'], 'measure ' + row['imya'])
    check(set(failed) == set(filter(None, row['ne_vypolneny'].split(';'))),
          'status ' + row['imya'])


def main():
    series = load(PREFIX + 'ryady.csv')
    check(len({(r['period'], r['data']) for r in series}) == len(series), 'unique daily rows')
    check(max(r['data'] for r in series) <= '2026-02-03', 'no holdout in daily export')
    primary = [r for r in series if r['period'] == 'osnovnoj']
    for r in series:
        for sid in GOALS:
            near(float(r[sid]) - float(r[sid + '_izb']), r['stavka_dnya'], 'cash identity')
    groups = {name: load(PREFIX + 'paket_' + name + '.csv')
              for name in ['stroki', 'kapital', 'zaem', 'sdvig', 'bez_bumagi', 'butstrap', 'gody', 'schetchiki']}
    for name in ['stroki', 'kapital', 'zaem', 'sdvig', 'bez_bumagi']:
        for row in groups[name]:
            audit_status(row)
    for period, end in zip(PERIODS, ['2026-02-03', '2025-12-31']):
        data = [r for r in primary if r['data'] <= end]
        base = next(r for r in groups['stroki'] if r['imya'] == 'osnovnaya' and r['srez'] == period)
        for sid in GOALS:
            for key, val in zip(KEYS[:2], metrics(data, sid, span('2022-01-01', end))):
                near(val, base[sid + '_' + key], period + ' ' + sid + ' ' + key)
    for row in groups['gody']:
        year = row['period'][:4]
        data = [r for r in primary if r['data'].startswith(year)]
        years = 1 if year != '2026' else span('2026-01-01', '2026-02-03')
        for sid in GOALS:
            for key, val in zip(KEYS[:2], metrics(data, sid, years)):
                near(val, row[sid + '_' + key], year + ' ' + sid + ' ' + key)
    trades = load(PREFIX + 'sdelki_podrobno.csv')
    check(max(r['data_vyhoda'] for r in trades) <= '2026-02-03', 'no holdout in trades')
    counts = [sum(r['period'] == 'osnovnoj' and r['strategiya'] == sid for r in trades) for sid in GOALS]
    check(counts == [167, 151], 'actual trades 167/151')
    reviews = load('PROSMOTRY.csv')
    openings = load('VOROTA_REESTR.csv')
    totals = next(r for r in groups['schetchiki'] if r['tip'] == 'itogo')
    check(int(totals['prosmotrov']) == len(reviews), 'review total')
    check(int(totals['otkrytij']) == len(openings), 'opening total')
    rounds = [r for r in groups['schetchiki'] if r['tip'] == 'krug']
    check(len(rounds) == 57 and sum(int(r['popytok']) for r in rounds) == 1552, 'rounds and attempts')
    report = ['# Закрытие пары BG11 / BI03 — К-073', '',
              'По сохранённой методике основная пара выполняет восемь целей на выборке отбора. '
              'На 2022–2025 Шарп S2 ниже цели; устойчивость достижения целей не подтверждена. '
              'Пара зафиксирована, статистическая значимость не установлена.', '',
              'S1 и S2 — один состав правил с разным сигналом и весом. '
              'Параметры, определения и исходные результаты не изменены.', '',
              'Ш — избыточный Шарп, Д — доходность, П — средняя просадка по бумагам, '
              'У — прибыльные дни; Д/П/У в %. Цели одинаковы для всех строк. '
              'Статусы считаются по точным числам CSV, округление только для показа.']
    for period in PERIODS:
        report.append('\n## Цель / факт / статус: ' + period)
        for name in ['stroki', 'kapital', 'zaem']:
            for row in groups[name]:
                if row['srez'] != period:
                    continue
                title = row['imya'] + (': заём ' + row['schet'] if name == 'zaem' else '')
                report.append('\n' + title)
                lines = ['     цель S1/S2     факт S1/S2    статус S1/S2']
                for i, key in enumerate(KEYS):
                    vals = [float(row[s + '_' + key]) for s in GOALS]
                    goals = [GOALS[s][i] for s in GOALS]
                    status = [('да' if (v <= g if i == 2 else v >= g) else 'нет') for v, g in zip(vals, goals)]
                    lines.append(f'{["Ш", "Д", "П", "У"][i]}    {goals[0]:5.2f}/{goals[1]:5.2f}    {vals[0]:5.2f}/{vals[1]:5.2f}    {status[0]}/{status[1]}')
                report.append(table(lines))
    report += ['\nЗаём a — по ночам; b — минимум один день. '
               'Короткие сделки внутридневные, поэтому a не меняет результат. '
               'Определения остальных строк — PARA_BG11_BI03_ogovorki.md.', '\n## Устойчивость']
    for period in PERIODS:
        report.append('\n' + period)
        for name in ['bez_bumagi', 'sdvig']:
            lines = ['строка                  Ш S1/S2       мера %']
            rows = [r for r in groups[name] if r['srez'] == period]
            for r in rows:
                lines.append(f'{r["imya"]:<24}{float(r["S1_sharpe_izbytochnyj"]):.2f}/{float(r["S2_sharpe_izbytochnyj"]):.2f}       {float(r["mera"]):.2f}')
            report.append(table(lines))
        boot = next(r for r in groups['butstrap'] if r['srez'] == period)
        report.append(table(['бутстрап 21 день, 5000 повторов', *[
            f'{sid}: 95% Ш {float(boot[sid + "_p2_5"]):.2f}–{float(boot[sid + "_p97_5"]):.2f}' for sid in GOALS],
            f'оба Ш не ниже цели: {float(boot["oba_dolya_ne_nizhe_celi"]) * 100:.2f}%']))
    report.append('\n## По годам')
    lines = ['период       Ш S1/S2     Д S1/S2     П S1/S2']
    for r in groups['gody']:
        pairs = ['/'.join(f'{float(r[sid + "_" + key]):.2f}' for sid in GOALS)
                 for key in KEYS[:3]]
        lines.append(f'{r["period"]:<13}' + '   '.join(pairs))
    report.append(table(lines))
    report.append('Доходность в этой таблице годовая; для января–февраля 2026 '
                  'доходность за отрезок отдельно указана в исходном paket_gody.csv. '
                  'Годовая строка 2026 не используется для выбора.')
    packet = (P / (PREFIX + 'paket.md')).read_bytes()
    inputs[PREFIX + 'paket.md'] = hashlib.sha256(packet).hexdigest()
    dsr_text = packet.decode().split('              PSR    N=116    N=394   N=1946\n')[1].split('```')[0]
    report.append('\nDSR из пакета (сохранённый расчёт, не новая оценка):')
    report.append(table(['              PSR    N=116    N=394   N=1946'] + dsr_text.strip().splitlines()))
    report += ['\n## Вердикт дополнительной проверки',
               'Подтверждена согласованность сохранённого пакета: статусы и меры всех строк, '
               'Шарп и доходность основной пары и годовых срезов, числа сделок и счётчики. '
               'Код проверки не импортирует движок. Это не повторная реконструкция сигналов из цен.',
               'Прежняя независимая проверка: VERIFY_PARA_PAKET.md. Её временный исходный код '
               'по указанному пути отсутствует. Расхождение на прежней ставке и независимость '
               'задержанного дневного входа остаются ограничениями; эта проверка их не закрывает.',
               '\n## Методика и границы',
               'Сохраняется календарная шкала Шарпа √(T/G), знаменатель — σ полной доходности; '
               'просадка — средняя арифметическая по 17 бумагам. Это существующие определения, '
               'а не новое решение владельца. При √252 S1 ниже цели. Данные индекса не дополнены, '
               'предел оборота остаётся по первому бару 09:50. Альтернативы не использованы для отбора.',
               f'Счёт: 57 кругов, 1552 попытки, {len(openings)} открытий, {len(reviews)} просмотров. '
               'По кругам: PARA_BG11_BI03_paket_schetchiki.csv. DSR и полный список умолчаний: '
               'PARA_BG11_BI03_paket.md и PARA_BG11_BI03_ogovorki.md.',
               '\n## Файлы',
               'Пакет: PARA_BG11_BI03_paket.md; правила: PARA_BG11_BI03_pravila.md; '
               'ряды: PARA_BG11_BI03_ryady.csv; сделки: PARA_BG11_BI03_sdelki_podrobno.csv. '
               'Входы портфеля и B/C/D: K073_portfolio_inputs.csv (оба среза, не складывать срезы). '
               'Доходности — доли капитала, без компаундирования, даты торговых дней; '
               'столбцы S1/S2 — полная, *_torg — торговая, *_izb — избыточная доходность. '
               'Подходы B/C/D не запускались. Отложенная выборка и текст диссертации не открывались.']
    (P / 'K073_REPORT.md').write_text('\n'.join(report) + '\n')
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=['srez'] + list(primary[0]), lineterminator='\n')
    writer.writeheader()
    for period, end in zip(PERIODS, ['2026-02-03', '2025-12-31']):
        writer.writerows(dict(srez=period, **r) for r in primary if r['data'] <= end)
    (P / 'K073_portfolio_inputs.csv').write_text(output.getvalue())
    for name, digest in inputs.items():
        check(hashlib.sha256((P / name).read_bytes()).hexdigest() == digest, 'unchanged ' + name)
    manifest = dict(status='passed', checks=len(checks), inputs=inputs,
                    outputs={name: hashlib.sha256((P / name).read_bytes()).hexdigest()
                             for name in ['K073_REPORT.md', 'K073_portfolio_inputs.csv']},
                    limitations=['No independent signal reconstruction', 'Legacy rate discrepancy unresolved',
                                 'Delayed daily entry not independently reconstructed'])
    (P / 'K073_validation.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'PASS: {len(checks)} checks; source files unchanged; report and portfolio inputs generated')


if __name__ == '__main__':
    main()
