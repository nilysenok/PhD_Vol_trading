"""К11-П п. 5: «будущее не влияет» своим способом. В копии матрицы в памяти портятся ВСЕ значения с датой >= 01.01.2020 (признаки, rv, close, jump, объём…) и цели, закрытые >= 01.01.2020
(y_h с датой цели tp_h >= 2020: значение - шум, дата цели сдвинута на +400 дней). Затем ФУНКЦИЯМИ ПАКЕТА (здесь вызов разрешён): st34_ryad.build (ряд lxc62g) и st35_derive.common_cells (общие деревья якоря 2019).
Ожидание: строки ряда с датой < 2020 и прогнозы ячейки 2019 года - побитно прежние; обратная проверка: порча 2017 года меняет строки 2019 (проверка не вхолостую).
Не пересчитывается (читается из готовых файлов): выбор 12 признаков по total_gain якоря Y-1 (gains/) и точка/число деревьев источника (json T12_28lxc62gvt).
Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p5_budushchee.py"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, ".")

MATRIX = "data/regen/gl3v/XGBTIK/matrica_234.parquet"
COLS = ["date", "ticker", "rv", "close", "jump", "rsv_neg", "volume"]
CUT = pd.Timestamp("2020-01-01")
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")


def corrupt(m: pd.DataFrame, cut: pd.Timestamp, seed: int, before: pd.Timestamp | None = None) -> pd.DataFrame:
    """Копия матрицы: значения строк с датой >= cut (и < before, если задано) испорчены; цели y_h, закрытые >= cut, - шум, tp_h + 400 дней."""
    rng = np.random.default_rng(seed)
    out = m.copy()
    sel = (out["date"] >= cut) & (out["date"] < before if before is not None else True)
    num = [c for c in out.columns if out[c].dtype == np.float64 and c not in ("y1", "y5", "y22")]
    for c in num:
        x = out.loc[sel, c].to_numpy(float) * np.exp(rng.normal(0, 1.5, int(sel.sum())))
        u = rng.random(len(x))
        x = np.where(u < 0.05, 0.0, np.where(u > 0.97, np.nan, x))
        out.loc[sel, c] = x
    for h in (1, 5, 22):
        late = (out[f"tp{h}"] >= cut) & (out[f"tp{h}"] < before if before is not None else True)
        out.loc[late, f"y{h}"] = np.exp(rng.normal(-8, 2, int(late.sum())))
        out.loc[late, f"tp{h}"] = out.loc[late, f"tp{h}"] + pd.Timedelta(days=400)
    return out


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True) if a[c].dtype.kind in "fc" else (a[c].to_numpy() == b[c].to_numpy()).all() for c in a.columns)


if __name__ == "__main__":
    from models_v2.gl3v.common import data
    from models_v2.gl3v.xgbtik import st27_cell, st31_reg, st34_ryad, st35_derive, st35_stages
    st35_stages.register()
    m = pd.read_parquet(MATRIX)
    panel = m[COLS + [f"{k}{h}" for k in ("y", "tp") for h in (1, 5, 22)]].reset_index(drop=True)
    bad = corrupt(m, CUT, 11)
    print("порча: строк с датой >= 2020:", int((m["date"] >= CUT).sum()), "значений y1 заменено:", int((bad["y1"] != m["y1"]).sum()))
    pbad = bad[COLS + [f"{k}{h}" for k in ("y", "tp") for h in (1, 5, 22)]].reset_index(drop=True)
    pr_c, pr_b = st31_reg.prep(panel), st31_reg.prep(pbad)
    opb = {}
    for h in (1, 5, 22):
        ref, _ = st34_ryad.build(panel, "lxc62g", h, pr_c)
        saved = st34_ryad.load_opora("lxc62g", h)
        s0 = saved.merge(ref, on=["ticker", "date"], suffixes=("_s", "_r"))
        eq0 = all(np.array_equal(s0[c + "_s"].to_numpy(), s0[c + "_r"].to_numpy(), equal_nan=True) for c in ("f", "opora", "repl", "n_par"))
        cor, _ = st34_ryad.build(pbad, "lxc62g", h, pr_b)
        opb[h] = cor
        pre = (ref["date"] < CUT).to_numpy()
        eq = same(ref[pre], cor[pre])
        a, b = ref.loc[~pre, "f"].to_numpy(), cor.loc[~pre, "f"].to_numpy()
        n_ch = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        # обратная проверка: порча 2017 года (значения и цели, закрытые в 2017) меняет строки 2019 (опора) и не трогает 2016
        b17 = corrupt(m, pd.Timestamp("2017-01-01"), 12, before=pd.Timestamp("2018-01-01"))
        p17 = b17[COLS + [f"{k}{hh}" for k in ("y", "tp") for hh in (1, 5, 22)]].reset_index(drop=True)
        c17, _ = st34_ryad.build(p17, "lxc62g", h, st31_reg.prep(p17))
        y = ref["date"].dt.year.to_numpy()
        nz = lambda a, b: int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())  # noqa: E731
        ch = {int(yy): nz(ref.loc[y == yy, "f"].to_numpy(), c17.loc[y == yy, "f"].to_numpy()) for yy in (2016, 2017, 2018, 2019)}
        print(f"h{h}: ряд на матрице = файл ряда: {eq0}; строк до 2020: {int(pre.sum())}, побитно прежние во всех столбцах: {eq}; строк с датой >= 2020 изменилось: {n_ch} из {int((~pre).sum())}; порча 2017: изменено строк по годам {ch}", flush=True)
    all_cols = data.feature_cols()
    for h, stage in ((1, "T28lxc62gv100"), (5, "T28lxc62gv25"), (22, "T28lxc62gv25")):
        comps = st27_cell.base_comps(bad)
        full = bad.join(comps).merge(opb[h][["ticker", "date", "opora"]], on=["ticker", "date"], how="left")
        full["bm"] = full["opora"]
        res = st35_derive.common_cells(full, "lxc62g", h, 2019, all_cols, list(TICKERS))
        mx, nb, n = 0.0, 0, 0
        for t in TICKERS:
            rows = res[t][stage][0]
            ref = pd.read_parquet(f"data/regen/gl3v/XGBTIK/cells/{stage}/{t}_h{h}_2019.parquet")
            assert len(rows) == len(ref) and (rows["date"].to_numpy() == ref["date"].to_numpy()).all()
            for c in ("yhat", "s2_tr", "s2_val"):
                mx = max(mx, float(np.max(np.abs(rows[c].to_numpy(float) - ref[c].to_numpy(float)))))
            nb += int((rows["yhat"].to_numpy() == ref["yhat"].to_numpy()).sum())
            n += len(rows)
        print(f"ячейка общих деревьев {stage} h{h} якорь 2019 на испорченных данных: строк {n}, побитно yhat {nb}, max |Δ| (yhat, s2_tr, s2_val) = {mx:.2e}", flush=True)
