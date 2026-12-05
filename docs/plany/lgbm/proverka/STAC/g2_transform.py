"""G2 (Г1a, Г1b, Г1e): преобразования стационарных видов — своим кодом против матрицы `lgbm_h22s`; усечение ряда по d; классификация по данным (автокорреляция уровня)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHECK_COLS = ["close_MOEXTL", "close_IMOEX", "brent", "key_rate_cbr", "fed_rate", "tbill_3m", "cpi_ru", "si_fut", "sp500", "wti"]


def main() -> None:
    pn = L.load_panel()
    print(f"панель dev: {len(pn)} строк, {pn['date'].nunique()} дат, {pn['date'].min().date()} … {pn['date'].max().date()}; бумаг {pn['ticker'].nunique()}")
    ext = L.ext_cols()
    # --- Г1b: классификация по имени (моя) против KLASSIFIKACIYA.csv
    kl = pd.read_csv(L.REPO / "docs/plany/lgbm/gipotezy_h22_r11/KLASSIFIKACIYA.csv").set_index("признак")
    mine = pd.Series({c: L.my_class(c) for c in ext})
    theirs = kl.loc[ext, "правило"].map({"S": "sta", "L": "lvl", "R": "lvl", "D": "der"})
    diff = mine[mine != theirs]
    print(f"Г1b классификация: мои классы {mine.value_counts().to_dict()}; расхождений с KLASSIFIKACIYA.csv: {len(diff)} {list(diff.index)[:5]}")
    lin = [c for c in L.LEVEL_LIN if kl.loc[c, "правило"] != "R"]
    ln_ = [c for c in L.LEVEL_LN if kl.loc[c, "правило"] != "L"]
    print(f"Г1b вид L / R: расхождений {len(lin) + len(ln_)} {lin + ln_}")
    # --- классификация по данным: автокорреляция первого порядка ряда даты
    ds = L.date_series(pn, ext)
    ac = {c: float(ds[c].autocorr(1)) for c in ext}
    ac = pd.Series(ac)
    sta_hi = ac[(mine == "sta") & (ac > 0.98)]
    lvl_lo = ac[(mine == "lvl") & (ac < 0.98)]
    print(f"Г1b по данным: 'стационарных' по моему правилу с автокорреляцией дня > 0,98: {len(sta_hi)} {dict(sta_hi.round(4))}; уровней с автокорреляцией < 0,98: {len(lvl_lo)} {dict(lvl_lo.round(4))}")
    ac.sort_values().to_csv(L.OUT / "G2_avtokorrelyaciya_ryadov.csv", header=["ac1"])
    # --- Г1a, Г1b: 10 столбцов × 40 дат: моё значение против матрицы проверяемого
    from models_v2.gl3v.lgbm_h22s import define as D, matrix as M
    pr, X, y, cols = M.build(L.R, "H22-61")
    mpr, mX, my, mcols = L.own_matrix61(pn)
    print(f"Г1b матрица: проверяемая {X.shape}, моя {mX.shape}; порядок и имена столбцов совпали: {list(cols) == list(mcols)}; ключи строк совпали: "
          f"{bool((pr[['ticker', 'date']].to_numpy() == mpr[['ticker', 'date']].to_numpy()).all())}; y совпал: {bool(np.array_equal(y, my))}")
    d_by_col = np.abs(X - mX).max(axis=0)
    bad = [(c, float(d)) for c, d in zip(cols, d_by_col) if d > 1e-12]
    print(f"Г1b все {len(cols)} столбцов по порядку: max |Δ| = {float(d_by_col.max()):.3e}; расходящихся столбцов (> 1e-12): {len(bad)} {bad[:6]}")
    rng = np.random.default_rng(7)
    dates = ds.index[ds.index >= "2014-06-01"]
    pick = sorted(rng.choice(len(dates), 40, replace=False))
    dts = [dates[i] for i in pick]
    ds_lvl = L.date_series(pn, list(L.LEVELS))
    rows = []
    for c in CHECK_COLS:
        full_u = L.u_of(ds_lvl[c].to_numpy(), c)
        kind = "L" if c in L.LEVEL_LN else "R"
        for f in ("d5", "d22", "d66", "dev252"):
            name = f"{c}__{f}"
            j = cols.index(name)
            fsr = L.series_feature(full_u, f)
            for d in dts:
                i = ds_lvl.index.get_loc(d)
                theirs_val = X[(pr["date"] == d).to_numpy(), j]
                mine_val = fsr[i]
                # усечение их функцией: ряд отрезан после d, значение на d
                xs = ds_lvl[c].iloc[: i + 1]
                o = D.Out(name, c, kind, 0, f)
                cut_val = float(D.derive(xs, o).iloc[-1])
                full_val = float(D.derive(ds_lvl[c], o).iloc[i])
                rows.append({"столбец": name, "дата": d.date(), "моё": mine_val, "их_усечённый": cut_val, "их_полный": full_val,
                             "в_матрице": float(theirs_val[0]) if len(theirs_val) else np.nan, "nan_у_меня": bool(np.isnan(mine_val))})
    t = pd.DataFrame(rows)
    ok = t[~t["nan_у_меня"]]
    d1 = float((ok["моё"] - ok["их_полный"]).abs().max())
    d2 = float((ok["их_усечённый"] - ok["их_полный"]).abs().max())
    d3 = float((ok["моё"] - ok["в_матрице"]).abs().max())
    print(f"Г1a/Г1b 10 столбцов-баз × 4 вида × 40 дат = {len(t)} значений, из них пустых у меня (прогрев) {int(t['nan_у_меня'].sum())}: max |моё − их полный| = {d1:.2e}; "
          f"max |их усечённый после d − их полный| = {d2:.2e} (окна с будущим нет, если 0); max |моё − значение в матрице| = {d3:.2e}")
    t.to_csv(L.OUT / "G2_40dat_10stolbcov.csv", index=False)
    # --- мутант: окно с будущим должно ловиться тем же сравнением (проверка чувствительности теста)
    mut_u = L.u_of(ds_lvl["close_MOEXTL"].to_numpy(), "close_MOEXTL")
    fut = pd.Series(mut_u).rolling(252, min_periods=22, center=True).mean().to_numpy()
    i0 = ds_lvl.index.get_loc(dts[20])
    print(f"мутант (центрированное окно) на дате {dts[20].date()}: отличие от моего dev252 = {abs((mut_u[i0] - fut[i0]) - L.series_feature(mut_u, 'dev252')[i0]):.3e} (> 0 — тест чувствителен)")
    # --- Г1e: даты панели — сессии; шаг календаря
    gaps = pd.Series(ds.index).diff().dt.days.dropna()
    print(f"Г1e сессий (различных дат панели) {len(ds)}; разрыв между соседними датами: макс {int(gaps.max())} дн., > 5 дн.: {int((gaps > 5).sum())}; бумаг на дату: min {int(pn.groupby('date')['ticker'].nunique().min())} max {int(pn.groupby('date')['ticker'].nunique().max())}")


if __name__ == "__main__":
    main()
