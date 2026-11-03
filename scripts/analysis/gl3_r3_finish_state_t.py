"""Complete CURRENT-final state t only, under owner's 'доделай все'.

No candidate/control opening, training, MCS, selection, or incumbent changes.
The general diagnostic reader remains closed. Existing output prevents reruns.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ftp_stats import qloss
from gl3_r3_stats import daily_moments, dm_moments, regime_features

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / 'data/regen'
BASE = REG / 'test_locked/_ishodnye/data/regen/test_locked'
OUT = ROOT / 'docs/tables/gl3_r3'
KEY = ['date', 'ticker', 'step']


def main():
    manifest = OUT / 'state_t_completion.json'
    if manifest.exists():
        raise SystemExit('State t already completed; use saved CSV/moments, no repeated reads.')
    previous = json.loads((OUT / 'diagnostics_manifest.json').read_text())
    reads = {}

    def read(path, columns):
        rel = str(path.relative_to(ROOT))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == previous['inputs'][rel], f'Current-final source changed: {rel}'
        reads[rel] = dict(sha256=digest, columns=columns)
        return pd.read_parquet(path, columns=columns)

    a = read(REG / 'features_pit_v3.parquet', ['date', 'ticker', 'rv', 'close_RVI'])
    regimes = regime_features(a)
    prior_means = pd.read_csv(OUT / 'current_regimes.csv')
    prior_dm = pd.read_csv(OUT / 'current_subperiod_dm.csv')
    rows, saved = [], []
    for h in (1, 5):
        y = read(BASE / f'final3/final_h{h}_test.parquet', KEY + ['rv_actual'])
        f = read(BASE / f'R2/final/final_d0_s2emb_h{h}_test.parquet', KEY + ['rv_pred'])
        b = read(BASE / f'R2/final/etalon_d0_s2emb_h{h}_test.parquet', KEY + ['har_corr'])
        d = y.merge(f, on=KEY, how='left', validate='1:1').merge(b, on=KEY, how='left', validate='1:1')
        d = d[d.rv_actual > 1e-12].sort_values(['date', 'ticker']).reset_index(drop=True)
        d = d.merge(regimes, on=['date', 'ticker'], how='left', validate='1:1')
        assert d.ticker.nunique() == 17
        assert d[['rv_pred', 'har_corr', 'tercile', 'rvi_high']].notna().all().all()
        delta = qloss(d.rv_actual.values, d.har_corr.values)-qloss(d.rv_actual.values, d.rv_pred.values)
        conditions = [('RV_low', d.tercile == 1), ('RV_mid', d.tercile == 2), ('RV_high', d.tercile == 3),
                      ('RVI_low', d.rvi_high.astype(float) == 0), ('RVI_high', d.rvi_high.astype(float) == 1)]
        for name, mask in conditions:
            moments = daily_moments(d, delta, mask.astype(float))[:, 0]
            dates = sorted(d.date.unique())
            dm = dm_moments(moments, h)
            mean = float(delta[mask].mean())
            old = prior_means[(prior_means.h == h) & (prior_means.regime == name)].iloc[0]
            assert abs(mean-old.mean_loss_advantage) < 1e-12
            assert int(mask.sum()) == old.n
            if name == 'RV_high':
                olddm = prior_dm[(prior_dm.h == h) & (prior_dm.reference == 'б') & prior_dm.period.str.startswith('верхний терциль')].iloc[0]
                assert abs(dm['t']-olddm.t) < 1e-12
            rows.append(dict(h=h, regime=name, mean_loss_advantage=mean, rows=int(mask.sum()), **dm))
            saved.extend(dict(h=h, regime=name, date=date, moment=float(v)) for date,v in zip(dates, moments))
    result = pd.DataFrame(rows)
    assert len(result) == 10 and result.t.notna().all()
    result.to_csv(OUT / 'current_state_hac.csv', index=False)
    moment_path = REG / 'gl3_r3/current_state_daily_moments.parquet'
    pd.DataFrame(saved).to_parquet(moment_path, index=False)
    payload = dict(scope='current_final_only_state_t', authorization='Owner: доделай все, following explicit scoped request to read incumbent/HAR-J(b) saved forecasts for missing t.',
                   round3_status='closed_without_new_candidate', new_candidate_control_opened=False,
                   opening_count_before=2, opening_count_after=2, new_candidates=0, new_fits=0,
                   rows_completed=10, previously_missing_t_completed=8, raw_control_read=True,
                   inputs=reads, moment_file=str(moment_path.relative_to(ROOT)),
                   moment_sha256=hashlib.sha256(moment_path.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   verification='10 means/counts match saved regimes; both RV_high t match prior DM to1e-12')
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
