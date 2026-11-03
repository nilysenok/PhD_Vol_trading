"""Owner-authorized item3: CURRENT final only, never round3 candidate forecasts.

Run after preregistration commit. This is not opening the new candidates.
No fitting, model selection, MCS or Holm. Sources explicitly enumerated.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ftp_stats import qloss
from gl3_r3_stats import daily_moments, dm_moments, gw_moments, regime_features

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / 'data/regen'
BASE = REG / 'test_locked/_ishodnye/data/regen/test_locked'
OUT = ROOT / 'docs/tables/gl3_r3'
KEY = ['date', 'ticker', 'step']
COLS = {'Гибрид': 'rv_pred', 'HAR-J (а)': 'har_raw', 'HAR-J (б)': 'har_corr'}


def current_frame(h, provenance):
    specs = [(BASE / f'final3/final_h{h}_test.parquet', KEY + ['rv_actual']),
             (BASE / f'R2/final/final_d0_s2emb_h{h}_test.parquet', KEY + ['rv_pred']),
             (BASE / f'R2/final/etalon_d0_s2emb_h{h}_test.parquet', KEY + ['har_raw', 'har_corr'])]
    frames = []
    for p, columns in specs:
        provenance[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
        f = pd.read_parquet(p, columns=columns)
        assert not f.duplicated(KEY).any()
        frames.append(f)
    d = frames[0].merge(frames[1], on=KEY, how='left', validate='1:1').merge(frames[2], on=KEY, how='left', validate='1:1')
    d = d[d.rv_actual > 1e-12].sort_values(['date', 'ticker']).reset_index(drop=True)
    assert d[list(COLS.values())].notna().all().all()
    assert (d[list(COLS.values())] > 0).all().all()
    assert d.ticker.nunique() == 17
    if h == 22:
        assert np.array_equal(d.rv_pred.values, d.har_corr.values)
    d['year'] = d.date.dt.year
    return d


def main():
    closure = OUT / 'closure.json'
    if closure.exists() and json.loads(closure.read_text()).get('status') == 'closed_without_new_candidate':
        raise PermissionError('Раунд3 закрыт владельцем: повторное чтение контроля запрещено; используйте сохранённые агрегаты.')
    # Fail before any full-period read unless the development protocol is committed.
    result = subprocess.run(['git', 'log', '-1', '--format=%H', '--', 'docs/preregistraciya_gl3_r3.md'],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    prereg_commit = result.stdout.strip()
    assert prereg_commit, 'No committed round3 preregistration'
    freeze_path = OUT / 'dev_freeze.json'
    freeze = json.loads(freeze_path.read_text())
    audit_path = OUT / 'dev_reader_audit.json'
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    for name, want in freeze['files'].items():
        got = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if got != want:
            # Preserve original freeze; documented reader repair may change only
            # code/tests, never frozen results or parameters.
            assert got == audit.get('updated_code_sha256', {}).get(name), name
            original = subprocess.check_output(['git', 'show', audit['original_prereg_commit']+':'+name], cwd=ROOT)
            assert hashlib.sha256(original).hexdigest() == want, name
    freeze_before = hashlib.sha256(freeze_path.read_bytes()).hexdigest()
    feature_path = REG / 'features_pit_v3.parquet'
    a = pd.read_parquet(feature_path, columns=['date', 'ticker', 'rv', 'close_RVI'])
    regimes = regime_features(a)
    provenance = {str(feature_path.relative_to(ROOT)): hashlib.sha256(feature_path.read_bytes()).hexdigest()}
    yearly, sub, shares, gw, regimes_rows, coverage, by_ticker = [], [], [], [], [], [], []
    for h in (1, 5, 22):
        d = current_frame(h, provenance)
        d = d.merge(regimes, on=['date', 'ticker'], how='left', validate='1:1')
        loss = {nm: qloss(d.rv_actual.values, d[c].values) for nm, c in COLS.items()}
        for nm, v in loss.items():
            d['L_'+nm] = v
        groups = [(str(y) + (' in-sample' if y <= 2021 else ''), g) for y, g in d.groupby('year')]
        groups += [('2022–2026 контроль, пул', d[d.year >= 2022]), ('2017–2026 пул', d)]
        yrvals = []
        for period, g in groups:
            row = dict(h=h, period=period, n=len(g), first=str(g.date.min().date()), last=str(g.date.max().date()))
            for nm in COLS:
                row[nm] = float(g['L_'+nm].mean())
            for ref in ('а', 'б'):
                nm = f'HAR-J ({ref})'
                row[f'gain_{ref}_pct'] = 100*(1-row['Гибрид']/row[nm])
                moments = daily_moments(g, g['L_'+nm]-g['L_Гибрид'], np.ones(len(g)))[:, 0]
                dm = dm_moments(moments, h)
                row[f'DM_{ref}_t'], row[f'DM_{ref}_p'], row[f'DM_{ref}_status'] = dm['t'], dm['p'], dm['status']
            yearly.append(row)
            if period[:4].isdigit() and 'пул' not in period:
                yrvals.append(row)
        means = dict(h=h, period='2017–2026 среднее лет, табл.3.7')
        means.update({nm: float(np.mean([r[nm] for r in yrvals])) for nm in COLS})
        yearly.append(means)
        for period, mask in [('2022', d.year == 2022), ('2020 март–май', d.date.between('2020-03-01', '2020-05-31')),
                             ('верхний терциль RV, 2017–2026', d.tercile == 3)]:
            g = d.loc[mask]
            for ref in ('а', 'б'):
                nm = f'HAR-J ({ref})'
                if 'терциль' in period:
                    moments = daily_moments(d, d['L_'+nm]-d['L_Гибрид'], mask.astype(float))[:, 0]
                else:
                    moments = daily_moments(g, g['L_'+nm]-g['L_Гибрид'], np.ones(len(g)))[:, 0]
                dm = dm_moments(moments, h)
                sub.append(dict(h=h, period=period, reference=ref, rows=len(g), selected_days=g.date.nunique(),
                                QLIKE_final=float(g.L_Гибрид.mean()), QLIKE_ref=float(g['L_'+nm].mean()),
                                **dm))
        for period, g in [('2017–2026 (2017–2021 in-sample)', d), ('2022–2026 контроль', d[d.year >= 2022])]:
            for ref in ('а', 'б'):
                diff = (g['L_'+f'HAR-J ({ref})']-g.L_Гибрид).groupby(g.ticker).mean()
                win = int((diff > 1e-12).sum()); lose = int((diff < -1e-12).sum()); tie = len(diff)-win-lose
                n = win+lose
                shares.append(dict(h=h, period=period, reference=ref, wins=win, losses=lose, ties=tie,
                                   fraction_of17=win/17, fraction_ex_ties=win/n if n else np.nan,
                                   p_binom=float(binomtest(win, n, .5, alternative='greater').pvalue) if n else np.nan,
                                   status='ok' if n else 'identical'))
                by_ticker += [dict(h=h, period=period, reference=ref, ticker=tk, mean_loss_advantage=float(v)) for tk,v in diff.items()]
        complete = d.tercile.notna() & d.rvi_high.notna()
        g = d.loc[complete].copy()
        delta = g['L_HAR-J (б)']-g.L_Гибрид
        one = np.ones(len(g))
        t2, t3 = (g.tercile == 2).astype(float), (g.tercile == 3).astype(float)
        high = g.rvi_high.astype(float)
        yind = [(g.year == y).astype(float) for y in sorted(g.year.unique())[1:]]
        instruments = {'RV_rank22_terciles': np.column_stack([one, t2, t3]),
                       'RVI_above_past_median': np.column_stack([one, high]),
                       'year': np.column_stack([one] + yind),
                       'joint': np.column_stack([one, t2, t3, high] + yind)}
        for name, z in instruments.items():
            mom = daily_moments(g, delta, z)
            gw.append(dict(h=h, instruments=name, n_instruments=z.shape[1], rows=len(g),
                           mean_loss_advantage=float(delta.mean()), **gw_moments(mom, h)))
        for name, mask in [('RV_low', g.tercile == 1), ('RV_mid', g.tercile == 2), ('RV_high', g.tercile == 3),
                           ('RVI_low', high == 0), ('RVI_high', high == 1)] + [(str(y), g.year == y) for y in sorted(g.year.unique())]:
            regimes_rows.append(dict(h=h, regime=name, n=int(mask.sum()), mean_loss_advantage=float(delta[mask].mean())))
        coverage.append(dict(h=h, n=len(d), tickers=d.ticker.nunique(), first=str(d.date.min()), last=str(d.date.max()),
                             per_year=d.groupby('year').size().to_dict(), GW_rows=int(complete.sum()),
                             n_2026_days=d.loc[d.year == 2026].date.nunique()))
    for name, data in [('current_yearly', yearly), ('current_subperiod_dm', sub), ('current_ticker_share', shares),
                       ('current_gw', gw), ('current_regimes', regimes_rows), ('current_tickers', by_ticker)]:
        pd.DataFrame(data).to_csv(OUT / f'{name}.csv', index=False)
    # All point estimates must reproduce the previous independent current-final task.
    previous = pd.read_csv(ROOT / 'docs/otchety/qlike_dissertation_final/results.csv')
    current = pd.DataFrame(yearly)
    checked = 0
    for h in (1, 5, 22):
        for period, oldperiod in [('2022–2026 контроль, пул', '2022–2026 (контроль, пул)'),
                                  ('2017–2026 среднее лет, табл.3.7', '2017–2026 (среднее лет, табл. 3.7)')]:
            for nm in COLS:
                v = current[(current.h == h) & (current.period == period)][nm].iloc[0]
                w = previous[(previous.h == h) & (previous.period == oldperiod) & (previous.model == nm)].QLIKE.iloc[0]
                assert abs(v-w) < 1e-12, (h, period, nm, v, w)
                checked += 1
    assert hashlib.sha256(freeze_path.read_bytes()).hexdigest() == freeze_before
    (OUT / 'diagnostics_manifest.json').write_text(json.dumps(dict(prereg_commit=prereg_commit,
        inputs=provenance, coverage=coverage, current_only=True, round3_control_opened=False,
        previous_task_checks=checked, dev_freeze_sha256=freeze_before,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), ensure_ascii=False, indent=2))
    print('Current-final diagnostics complete; previous QLIKE checks:', checked)
    print(pd.DataFrame(gw).to_string(index=False))
    print(pd.DataFrame(shares).to_string(index=False))


if __name__ == '__main__':
    main()
