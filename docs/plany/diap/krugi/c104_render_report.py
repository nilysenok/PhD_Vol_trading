"""C104 POSTREPORT: render saved result JSON only, with reproducible --check.

No market, strategy, financial or model imports; no historical computations.
The exact copied result and the report are outside the frozen RUN/proof scope.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent
SOURCE = 'data/run/diap_c104_author_01/selected/result.json'
SOURCE_SHA = '39ef2422368517913bf893d668a3bebed8d663c2d73c2206a3cf8ef2f50e6fe6'
NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
VIEWS = ('original_unmasked_standard', 'original_cut_standard',
         'normalized_cut_standard', 'normalized_cut_fullraw')
KEYS = ('sharpe_ew', 'dohodnost_pct', 'ekspoziciya_pct',
        'sdelok_vhodov_v_god', 'prosadka_pct', 'dolya_pribylnyh_dnej_pct',
        'without_best5', 'mera')
FAILURES = (('sharpe>=1.5', 'S'), ('all_years>0', 'A'),
            ('drawdown>=control', 'D'), ('measure<=control', 'M'),
            ('without_best5', 'W'))


def rows(result):
    out = []
    for name in NAMES:
        centre = result['centres'][name]
        failure = ','.join(code for key, code in FAILURES
                           if not centre['primary_screen']['conditions'][key])
        out.append((name, centre['metrics'], failure or 'PASS'))
    for strategy in ('S5', 'S6'):
        for index, view in enumerate(VIEWS, 1):
            out.append((f'{strategy}-C{index}',
                        result['controls'][strategy]['views'][view]['metrics'], 'контроль'))
    return out


def render(result):
    records = rows(result)
    lines = ['# C104: сохранённый разработочный результат', '',
        'Точный JSON: [c104_result.json](c104_result.json).',
        'SHA источника проверяется renderer; JSON — точная копия.', '',
        '6 центров; 2 контроля × 4 фиксированных view.',
        'Новых гипотез 6. Все отклонены: Sharpe < 1.5.',
        'V/OOS нет. Соседи, корреляции, random, second-parts',
        'и дополнительные 12 бумаг не считались.', '']
    lines += compact_table(records, 'A', ('Ш', 'доход%', 'DD,п.п.', 'дни%'), KEYS[:2]+KEYS[4:6])
    lines += compact_table(records, 'B', ('эксп%', 'вход/г', 'W5', 'мера%'), KEYS[2:4]+KEYS[6:], True)
    lines += ['S: Sharpe < 1.5; A: не все годы > 0;',
        'D: DD хуже primary control; M: мера хуже контроля;',
        'W: W5 ниже 0.7 (S5) / 1.0 (S6). ref = контроль.', '']
    lines += compact_table(records, 'C', ('R1', 'R2', '2015', '2016', '2017'),
                           ('R1', 'R2', '2015', '2016', '2017'))
    lines += compact_table(records, 'D', ('2018', '2019', '2020', '2021'),
                           ('2018', '2019', '2020', '2021'))
    lines += legend()
    if max(map(len, lines)) > 60:
        raise ValueError('Report line exceeds sixty characters')
    return ('\n'.join(lines)+'\n').encode()


def compact_table(records, label, headers, keys, flags=False):
    lines = [label, '```text', 'ID    '+' '.join(f'{x:>9}' for x in headers)+(' флаги' if flags else '')]
    for name, metrics, refusal in records:
        values = [metrics['years'][key] if key.isdigit() else metrics[key] for key in keys]
        if flags:
            values[-1] *= 100
        suffix = ' '+('ref' if refusal == 'контроль' else refusal) if flags else ''
        lines.append(f'{name:<6}'+' '.join(f'{value:9.4f}' for value in values)+suffix)
    return lines+['```', '']


def legend():
    return ['Ш, W5, R1/R2, годы: Sharpe EW.',
        'R1: 2015–2018; R2: 2019–2021.',
        'Доход: %/год; дни: прибыльные дни, %; эксп.: %.',
        'Вход/г: входов на бумагу в год; мера% = 100 × fraction.',
        'DD: п.п. накопленного contract net, не cash NAV loss.',
        'C1: original_unmasked_standard;',
        'C2: original_cut_standard;',
        'C3: normalized_cut_standard;',
        'C4: normalized_cut_fullraw (PRIMARY control).',
        'Период 2015-01-01–2021-12-30; 2014 — прогрев.',
        '17 бумаг, size1, без плеча; poz/net линейная, /17.',
        'Комиссия 0.05% × abs(Δx); next available open.',
        'Стандарт: будни 10:00–18:59; fullraw: утро/вечер.',
        'Cut: серия из прогрева удалена до наблюдённого нуля.',
        'IRAO с 20.01.2015: OHLC/DPS ÷100, объём ×100;',
        'прошлое не переписывается.',
        'W5: целые ненулевые серии; C1 — E child-trade reference.',
        'Sob контролей: unavailable_public_E_API;',
        'исполнения сохранены. POSTREPORT округлён до 4 знаков.']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/SOURCE)
    parser.add_argument('--report', type=Path, default=BASE/'c104_setka.md')
    parser.add_argument('--copy', type=Path, default=BASE/'c104_result.json')
    parser.add_argument('--check', action='store_true', help='read-only exact reproduction')
    parser.add_argument('--replace-report', action='store_true', help='replace only rendered Markdown')
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Saved source JSON does not match frozen author result SHA')
    report = render(json.loads(raw))
    outputs = ((args.copy, raw), (args.report, report))
    if args.check:
        for path, expected in outputs:
            if path.read_bytes() != expected:
                raise ValueError(f'POSTREPORT reproduction mismatch: {path}')
        print('PASS: saved JSON exact copy and report reproduced; historical_reruns=0')
    else:
        if args.replace_report:
            if args.copy.read_bytes() != raw:
                raise ValueError('Refuse replacing exact saved JSON copy')
            args.report.write_bytes(report)
            print('Updated POSTREPORT Markdown only; historical_reruns=0')
            return
        if any(path.exists() for path, _ in outputs):
            raise FileExistsError('Refuse overwriting existing POSTREPORT outputs')
        for path, content in outputs:
            with path.open('xb') as stream:
                stream.write(content)
        print('Created exact saved JSON copy and report; historical_reruns=0')


if __name__ == '__main__':
    main()
