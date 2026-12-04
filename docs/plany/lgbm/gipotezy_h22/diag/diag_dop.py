"""Дополнение к diag_h22.py (лист В1-H22): сочетания слоёв с MON и храповиком, устойчивость «срез → пол» к якорям. Только dev (t⁺ ≤ 31.12.2021), без обучения.

Запуск из корня копии:  python3 docs/plany/lgbm/gipotezy_h22/diag/diag_dop.py --write | --check
Кадр, защита окна, PIT-выбор и строка таблицы — из diag_h22 (тот же код); пишет D6_dop.csv. Все числа — «потолок / диагностика».
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_h22 as M  # noqa: E402

OUT = HERE / "D6_dop.csv"


def table() -> pd.DataFrame:
    D = M.frame()
    C = M.Ctx(D)
    if D["tp"].max() > M.CUT:
        raise SystemExit("отказ: t⁺ > 31.12.2021")
    R = []
    add = lambda *a, **k: R.append(C.row(*a, **k))  # noqa: E731
    f, g5, a2 = D["f"].to_numpy(), np.nan_to_num(D["g504"].to_numpy(), nan=0.0), D["m252"].to_numpy()
    wx = C.pit(lambda ww: M.xs(D, a2, ww), M.GW)
    fx = M.xs(D, a2, wx)
    kc = C.pit(lambda kk: np.maximum(fx, kk * g5), M.GK)
    fc = np.maximum(fx, kc * g5)
    add("срез m252 (w PIT) → пол g504 (κ PIT) против F3", fc, "PIT")
    # обратный порядок слоёв
    kf = C.pit(lambda kk: np.maximum(f, kk * g5), M.GK)
    ff = np.maximum(f, kf * g5)
    Df = D.assign(ff=ff)
    wf = C.pit(lambda ww: M.xs(Df, a2, ww, "ff"), M.GW)
    add("пол g504 → срез m252 (обратный порядок) против F3", M.xs(Df, a2, wf, "ff"), "PIT")
    # устойчивость «срез → пол» к якорям (якорь среза × якорь пола)
    for As in ("m252", "g504", "a66"):
        for Af in ("g378", "g504", "g630", "q504", "m504"):
            if (As, Af) == ("m252", "g504"):
                continue
            a = D[As].to_numpy()
            w = C.pit(lambda ww: M.xs(D, a, ww), M.GW)
            x = M.xs(D, a, w)
            af = np.nan_to_num(D[Af].to_numpy(), nan=0.0)
            k = C.pit(lambda kk: np.maximum(x, kk * af), M.GK)
            add(f"срез {As} → пол {Af} (PIT) против F3", np.maximum(x, k * af), "PIT")
    # MON (сохранённый ряд T3c11.M22) со слоями
    D2 = D
    wm = C.pit(lambda ww: M.xs(D2, a2, ww, "mon"), M.GW)
    fxm = M.xs(D2, a2, wm, "mon")
    km = C.pit(lambda kk: np.maximum(fxm, kk * g5), M.GK)
    fm = np.maximum(fxm, km * g5)
    note = "full MON просмотрен ранее (T4/K3/K3_CMP.md)"
    add("MON против F3", D["mon"].to_numpy(), "сохранённый ряд", note=note)
    add("MON + срез → пол (PIT) против F3", fm, "PIT", note=note)
    add("MON + срез → пол (PIT) против MON", fm, "PIT", base="mon", note=note)
    add("MON + срез (PIT) против MON", fxm, "PIT", base="mon", note=note)
    # храповик: память собственного прогноза (асимметричная), полураспад 126, доля 0,75
    Ds = D.sort_values(["ticker", "date"])

    def ratchet(v: np.ndarray, hl: int = 126, share: float = 0.75) -> np.ndarray:
        s = pd.Series(v, index=D.index).loc[Ds.index]
        sa = s.groupby(Ds["ticker"], sort=False).transform(lambda q: q.ewm(halflife=hl).mean()).reindex(D.index).to_numpy()
        return np.maximum(v, share * sa)
    add("храповик max(F3, 0,75·EWMA F3 hl 126) против F3", ratchet(f), "фикс.")
    add("срез → пол → храповик против F3", ratchet(fc), "PIT + фикс.")
    add("срез → пол → храповик против «срез → пол»", ratchet(fc), "PIT + фикс.", base=fc)
    for hl in (22, 66):
        add(f"срез → пол → храповик hl {hl} против «срез → пол»", ratchet(fc, hl), "PIT + фикс.", base=fc)
    # частичная поправка поверх «срез → пол» (остался ли общий запас уровня)
    add("«срез → пол»·mean(RV/F) общий (оракул) против «срез → пол»", fc * float((D["rv"] / fc).mean()), "оракул", base=fc)
    yr = D["yr"].to_numpy()
    add("«срез → пол»·mean(RV/F)_года (оракул) против «срез → пол»", fc * (D["rv"] / fc).groupby(yr).transform("mean").to_numpy(), "оракул", base=fc)
    # потери по кварталам: где слой выигрывает
    return pd.DataFrame(R)


def quarters() -> pd.DataFrame:
    D = M.frame()
    C = M.Ctx(D)
    f, g5, a2 = D["f"].to_numpy(), np.nan_to_num(D["g504"].to_numpy(), nan=0.0), D["m252"].to_numpy()
    kf = C.pit(lambda kk: np.maximum(f, kk * g5), M.GK)
    wx = C.pit(lambda ww: M.xs(D, a2, ww), M.GW)
    fx = M.xs(D, a2, wx)
    kc = C.pit(lambda kk: np.maximum(fx, kk * g5), M.GK)
    per = D["date"].dt.to_period("Q").astype(str)
    g = lambda v: pd.Series(np.asarray(v), index=D.index).groupby(per).mean()  # noqa: E731
    return pd.DataFrame({"QLIKE_F3": g(M.ql(D["rv"], f)), "QLIKE_пол": g(M.ql(D["rv"], np.maximum(f, kf * g5))), "QLIKE_срез": g(M.ql(D["rv"], fx)),
                         "QLIKE_срез→пол": g(M.ql(D["rv"], np.maximum(fx, kc * g5))), "доля_строк_на_полу": g((kf * g5 > f).astype(float)),
                         "κ_пола": g(kf), "w_среза": g(wx)}).reset_index(names="квартал")


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print("использование: diag_dop.py --write | --check")
        return 2
    out = {"D6_dop.csv": table(), "D7_kvartaly_sloi.csv": quarters()}
    bad = []
    for name, df in out.items():
        p = HERE / name
        if a == ["--write"]:
            df.to_csv(p, index=False, float_format="%.6f")
            continue
        if not p.exists():
            bad.append(f"{name}: нет файла")
            continue
        old = pd.read_csv(p)
        new = pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False, float_format="%.6f")))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{name}: форма")
            continue
        for c in old.columns:
            if pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(old[c]):
                if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                    bad.append(f"{name}:{c}")
            elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
                bad.append(f"{name}:{c}")
    if a == ["--check"]:
        print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    print("write: OK, строк", len(out["D6_dop.csv"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
