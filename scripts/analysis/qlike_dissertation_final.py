"""Owner class C: score saved F_h(d0), no fitting or forecast mutation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ftp_stats import dm_main, qloss

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/regen/test_locked/_ishodnye/data/regen/test_locked'
OUT = ROOT / 'docs/otchety/qlike_dissertation_final'
KEY = ['date', 'ticker', 'step']
MODELS = {'Гибрид': 'rv_pred', 'HAR-J (а)': 'har_raw', 'HAR-J (б)': 'har_corr'}


def main():
    OUT.mkdir(exist_ok=True)
    rows, provenance, coverage = [], {}, []
    for h in (1, 5, 22):
        paths = [BASE / f'final3/final_h{h}_test.parquet',
                 BASE / f'R2/final/final_d0_s2emb_h{h}_test.parquet',
                 BASE / f'R2/final/etalon_d0_s2emb_h{h}_test.parquet']
        frames = []
        for p, cols in zip(paths, [KEY + ['rv_actual'], KEY + ['rv_pred'], KEY + ['har_raw', 'har_corr']]):
            provenance[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
            f = pd.read_parquet(p, columns=cols)
            assert not f.duplicated(KEY).any()
            frames.append(f)
        d = frames[0].merge(frames[1], on=KEY, how='left', validate='one_to_one').merge(frames[2], on=KEY, how='left', validate='one_to_one')
        d = d[d.rv_actual > 1e-12].sort_values(['date', 'ticker']).reset_index(drop=True)
        assert d[list(MODELS.values())].notna().all().all()
        assert (d[list(MODELS.values())] > 0).all().all()
        assert d.ticker.nunique() == 17
        d['year'] = d.date.dt.year
        coverage.append(dict(h=h, n=len(d), tickers=sorted(d.ticker.unique()), first=str(d.date.min()), last=str(d.date.max()), by_year=d.groupby('year').size().to_dict()))
        groups = [(str(y), g) for y, g in d.groupby('year')]
        groups += [('2017–2026 (пул)', d), ('2022–2026 (контроль, пул)', d[d.year >= 2022])]
        for period, g in groups:
            q = {m: float(qloss(g.rv_actual.values, g[c].values).mean()) for m, c in MODELS.items()}
            for m, v in q.items():
                rows.append(dict(h=h, period=period, model=m, QLIKE=v, n=len(g)))
            for name, ref in [('а', 'har_raw'), ('б', 'har_corr')]:
                rows.append(dict(h=h, period=period, model=f'Выигрыш к ({name}), %', QLIKE=100 * (1 - q['Гибрид'] / q[f'HAR-J ({name})']), n=len(g)))
                dm = dm_main(g, ref, h)
                rows.append(dict(h=h, period=period, model=f'DM к ({name})', t=dm['t'], p=dm['p_one'], n=dm['n']))
        for m in MODELS:
            vals = [r['QLIKE'] for r in rows if r['h'] == h and r['model'] == m and r['period'].isdigit()]
            assert len(vals) == 10
            rows.append(dict(h=h, period='2017–2026 (среднее лет, табл. 3.7)', model=m, QLIKE=float(np.mean(vals))))
        for name in ('а', 'б'):
            av = {r['model']: r['QLIKE'] for r in rows if r['h'] == h and r['period'] == '2017–2026 (среднее лет, табл. 3.7)'}
            rows.append(dict(h=h, period='2017–2026 (среднее лет, табл. 3.7)', model=f'Выигрыш к ({name}), %', QLIKE=100 * (1-av['Гибрид']/av[f'HAR-J ({name})'])))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'results.csv', index=False)
    (OUT / 'provenance.json').write_text(json.dumps(dict(inputs=provenance, coverage=coverage), ensure_ascii=False, indent=2))
    lines = ['# QLIKE финальных моделей на сетке диссертации', '',
             'Источник: сохранённый F_h(d0), s² t−1 с эмбарго; h=22 = HAR-J (б). Полные исходные копии `_ishodnye` использованы потому, что рабочие файлы разделены по периодам. Обучения нет.', '',
             'QLIKE = y/p − ln(y/p) − 1; пул 17 тикеров, кадр final3, y > 1e−12. Без исключения точек перед закрытием биржи. Среднее табл. 3.7 — равновесное среднее десяти годовых QLIKE. Контроль карточки — пул наблюдений, не среднее лет.', '',
             'DM: дневное среднее по тикерам разности потерь (эталон − гибрид), Newey–West, лаг h−1; p одностороннее (гибрид лучше). Для тождественных рядов t=0, p=0,5. DM для среднего лет показан на полном ряду 2017–2026. 2017–2021 — in-sample по отбору, не независимая оценка.', '']
    periods = [str(y) for y in range(2017, 2027)] + ['2017–2026 (среднее лет, табл. 3.7)', '2022–2026 (контроль, пул)']
    for h in (1, 5, 22):
        lines += [f'## h={h}', '', '| Период | Гибрид | HAR-J (а) | HAR-J (б) | Выигрыш к (а), % | к (б), % | DM (а), t/p | DM (б), t/p |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for p in periods:
            rs = result[(result.h == h) & (result.period == p)].set_index('model')
            dp = '2017–2026 (пул)' if 'среднее лет' in p else p
            ds = result[(result.h == h) & (result.period == dp)].set_index('model')
            label = p + (' — in-sample' if p.isdigit() and int(p) <= 2021 else '')
            if p == '2026': label = '2026, янв–фев (доступная часть)'
            cells = [f'{rs.loc[m,"QLIKE"]:.4f}' for m in MODELS]
            cells += [f'{rs.loc[f"Выигрыш к ({a}), %","QLIKE"]:+.2f}' for a in ('а', 'б')]
            cells += [f'{ds.loc[f"DM к ({a})","t"]:.3f} / {ds.loc[f"DM к ({a})","p"]:.4g}' for a in ('а', 'б')]
            lines.append('| ' + ' | '.join([label] + cells) + ' |')
        lines.append('')
    lines += ['## Было / стало', '', '| h | Диссертация: гибрид | Диссертация: HAR-J | Сейчас: гибрид, среднее лет | Сейчас: HAR-J (а) | Сейчас: HAR-J (б) | Контроль, пул | Карточка | Δ к карточке |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for h, old, har, card in zip((1,5,22), (.376,.762,.888), (.524,.796,.961), (.540,.535,.538)):
        av = result[(result.h == h) & (result.period == periods[-2])].set_index('model')
        ctrl = result[(result.h == h) & (result.period == periods[-1]) & (result.model == 'Гибрид')].QLIKE.iloc[0]
        assert abs(ctrl - card) < 0.0006, (h, ctrl, card)
        lines.append(f'| {h} | {old:.3f} | {har:.3f} | {av.loc["Гибрид","QLIKE"]:.6f} | {av.loc["HAR-J (а)","QLIKE"]:.6f} | {av.loc["HAR-J (б)","QLIKE"]:.6f} | {ctrl:.6f} | {card:.3f} | {ctrl-card:+.6f} |')
    lines += ['', 'Числа диссертации предоставлены владельцем. h=1/5 совпадают при округлении до трёх знаков. h=22: 0,537491515 → 0,537 при прямом округлении; карточка 0,538 получается через промежуточное 0,5375 (двойное округление). Это расхождение округления, а не прогнозов.', '', 'Покрытие после фильтра цели:', '']
    lines += [f'- h={c["h"]}: {c["n"]} наблюдений; {c["first"]} — {c["last"]}.' for c in coverage]
    lines += ['', 'Январь–февраль 2026 представлен только датами с сохранёнными прогнозами и наблюдаемой целью; весь февраль не покрыт. SHA-256 входов и точное покрытие по годам: `provenance.json`. Числа без округления и DM: `results.csv`.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-13:]))


if __name__ == '__main__':
    main()
