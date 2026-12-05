"""G1: какую матрицу и какие столбцы читают члены h22 (F3 = T3c3.NOES, MON = T3c11.M22) на самом деле.
Источники правды (не описания): (1) вызов обучения — `t3c3.fit.run_series` → `c2core.matrix2(22, 'mix_med', 'ln', scope)` и `lgbm_h22n.panel.build_matrix` (код; места вызова процитированы в VERIFY_PRIZN.md);
(2) паспорта шагов `T3c3.NOES.h22.s*.json` / `T3c11.M22.h22.s*.json` (n_features, n_fit, steps); (3) модели, обученные проверяющим (models/*.txt: num_feature, порядок = config.json);
(4) независимая сборка матрицы: features_all (23 собственных) + features_pit_v3 (211 внешних), заполнение медианой ≤ 2017-12-31, сравнение побайтно с матрицей проекта. Только dev."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import prizn_lib as L  # noqa: E402


def mine(cols: list) -> tuple:
    own = [c for c in cols if c in L.OWN]
    ext = [c for c in cols if c not in L.OWN]
    a = L.read_dev(L.R / "moex_volatility/data/features/features_all.parquet", "date", ["date", "ticker", "rv"] + [c for c in own if c != "rv"])
    p = L.read_dev(L.R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + ext)
    df = a.merge(p, on=["date", "ticker"], how="inner", validate="one_to_one")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    train = df[df["date"] <= "2017-12-31"]
    nan_cells = int(df[[c for c in cols if c != "rv"]].isna().sum().sum())
    for c in cols:
        if c != "rv":
            m = train[c].median()
            df[c] = df[c].fillna(float(m) if pd.notna(m) else 0.0)
    g = df.groupby("ticker", sort=False)
    df["y"], df["tp"] = g["rv"].shift(-22), g["date"].shift(-22)
    pr = df[df["y"].notna()].reset_index(drop=True)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    return pr, X, nan_cells, df


def main() -> None:
    cols = L.feature_cols()
    print(f"config.json: {len(cols)} признаков; уникальных {len(set(cols))}; собственных {sum(c in L.OWN for c in cols)}; внешних {sum(c not in L.OWN for c in cols)}")
    assert not [c for c in cols if c.endswith("_days_since_upd")], "8 `*_days_since_upd` не должны входить"
    from models_v2.gl3v.lgbm_h22n import panel
    pr, X, y, pcols = panel.build_matrix(L.R)
    assert list(pcols) == cols, "порядок столбцов матрицы проекта ≠ config.json"
    mpr, mX, nan_cells, full = mine(cols)
    mpr = mpr[(mpr["tp"] <= L.CUT)].reset_index(drop=True)
    k1 = pd.MultiIndex.from_frame(pr[["date", "ticker"]])
    k2 = pd.MultiIndex.from_frame(mpr[["date", "ticker"]])
    assert len(k1) == len(k2) and (k1.sort_values() == k2.sort_values()).all(), f"ключи пар: проект {len(k1)}, мои {len(k2)}"
    order = pd.Series(np.arange(len(k2)), index=k2).reindex(k1).to_numpy()
    equal = np.array_equal(X, mX[order])
    diff_cols = [] if equal else [c for j, c in enumerate(cols) if not np.array_equal(X[:, j], mX[order][:, j])]
    print(f"матрица проекта (`lgbm_h22n.panel.build_matrix`): {X.shape}; моя независимая сборка: {mX.shape}; побайтно равны на общих парах: {equal}; различающихся столбцов: {len(diff_cols)} {diff_cols[:5]}")
    print(f"пар h22 в dev: {len(pr)}; макс. дата {pr['date'].max().date()}, макс. t⁺ {pr['tp'].max().date()}; ячеек NaN до заполнения медианой (234 столбца, все строки dev): {nan_cells}")
    # внешние = features_pit_v3, собственные = features_all (не pit)
    pit = L.read_dev(L.R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + cols)
    pit = pit.set_index(["date", "ticker"]).loc[k1][cols].to_numpy(float)
    ext_j = [j for j, c in enumerate(cols) if c not in L.OWN]
    own_j = [j for j, c in enumerate(cols) if c in L.OWN]
    nz = np.isfinite(pit)  # NaN → медиана, ±inf → 0 в матрице проекта: сравниваем только конечные значения pit
    eq_ext = np.array_equal(X[:, ext_j][nz[:, ext_j]], pit[:, ext_j][nz[:, ext_j]])
    d_own = np.zeros(len(cols), int)
    for j in own_j:
        ok = nz[:, j]
        d_own[j] = int((~np.isclose(X[ok, j], pit[ok, j], rtol=1e-9, atol=1e-14)).sum())
    print(f"внешние 211: значения матрицы = features_pit_v3 (где не NaN): {eq_ext}; собственные 23: ячеек, отличных от features_pit_v3 (срез 18:50): {int(d_own.sum())} в {int((d_own > 0).sum())} столбцах из 23; "
          f"в строках до 2020-06-22: {int(sum(((~np.isclose(X[(pr['date'] < '2020-06-22').to_numpy() & nz[:, j], j], pit[(pr['date'] < '2020-06-22').to_numpy() & nz[:, j], j], rtol=1e-9, atol=1e-14)).sum()) for j in own_j))}")
    un = [c for c in L.UNCLEAR if c in cols]
    a = pd.read_csv(L.REPO / "docs/plany/lgbm/s0/AUDIT_S0.csv")
    audit_unclear = sorted(a.loc[a["вердикт_pit_v3"] == "неясно", "признак"])
    print(f"20 «неясных» AUDIT_S0 (вердикт_pit_v3): {len(audit_unclear)}; из них среди 234 входов моделей: {sum(c in cols for c in audit_unclear)}; совпадают с UNCLEAR проверяющего: {sorted(un) == audit_unclear}")
    # паспорта шагов
    for stem in ("T3c3.NOES", "T3c11.M22"):
        for s in (42, 43, 44):
            m = json.loads((L.R / f"data/regen/gl3v/T3/{stem}.h22.s{s}.json").read_text())
            print(f"паспорт {stem} s{s}: n_features {m.get('n_features')}, шагов {len(m['steps'])}, n_fit по шагам {[st['n_fit'] for st in m['steps']]}, макс. t⁺ обучения {[st['max_tp_fit'] for st in m['steps']]}")
    # модели проверяющего
    for st in ("A.s42.y2020", "M_A.s42.y2020"):
        txt = (L.OUT / "models" / f"{st}.txt").read_text()
        nf = int([ln for ln in txt.splitlines() if ln.startswith("max_feature_idx=")][0].split("=")[1]) + 1
        names = [ln for ln in txt.splitlines() if ln.startswith("feature_names=")][0].split("=")[1].split()
        g = pd.read_csv(L.OUT / "models" / f"{st}.gain.csv")["признак"].tolist()
        print(f"модель {st}: признаков в модели {nf}; имена в файле модели {names[0]}…{names[-1]}; порядок gain.csv = config.json: {g == cols}; признаков с gain > 0: {int((pd.read_csv(L.OUT / 'models' / f'{st}.gain.csv')['gain'] > 0).sum())}")
    t5 = pd.read_csv(L.OUT / "T5_izvestnyj_otvet.csv")
    print("T5 (известный ответ, шаг 2020):\n", t5.to_string(index=False))


if __name__ == "__main__":
    main()
