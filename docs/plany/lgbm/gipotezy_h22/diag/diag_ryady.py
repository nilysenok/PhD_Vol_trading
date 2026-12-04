"""Лист В1-H22: ln-уровень и QLIKE всех сохранённых рядов ступеней LightGBM h22 на dev и их сравнение с F3 при выровненном уровне (одинаковый слой «пол» и «срез → пол»).

Запуск из корня копии:  python3 docs/plany/lgbm/gipotezy_h22/diag/diag_ryady.py --write | --check
Только dev (t⁺ ≤ 31.12.2021), без обучения; кадр, защита окна, PIT-выбор и строка таблицы — из diag_h22. Пишет D8_ryady.csv. Числа — «потолок / диагностика».
Вопрос: отклонённые ступени проиграли структурой или тем, что у них другой ln-уровень (меньше «страховки»)?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_h22 as M  # noqa: E402

T3 = "data/regen/gl3v/T3/"
# id ряда → что это (GIPOTEZY.md § 3.3); берётся ряд s0 (среднее зёрен), иначе геометрическое среднее зёрен 42–44
IDS = {"T3c2.F2": "итог цикла 2: gbdt + ранняя остановка", "T3.S0": "dart, воспроизведение печатного ряда (1 зерно)", "T3c2.C1.c2": "контроль к1 без модели",
       "T3c2.Y1": "цикл 2: цель ln(RV/rv_m), с ранней остановкой", "T3c4.NR2av": "NR2 регуляризация", "T3c4.SHR": "SHR сжатие формы",
       "T3c6.G22av": "G22 цель gamma", "T3c6.A22av": "A22 23 собственных признака", "T3c6.T22av": "T22 цель — среднее окна",
       "T3c7.MONav": "MON монотонность (цикл 7)", "T3c7.WDav": "WD веса по возрасту", "T3c7.LVav": "LV 46 листьев", "T3c7.S10av": "S10 10 зёрен",
       "T3c8.L1av": "L1 слой КЛ1", "T3c8.SMav": "SM сглаживание выхода", "T3c8.LMav": "LM признаки долгой памяти", "T3c8.QOav": "QO цель QLIKE",
       "T3c9.AGav": "AG агрегат подотрезков", "T3c9.MKav": "MK рыночные признаки", "T3c9.LVav": "LV уровень 252 и 504 признаками",
       "T3c10H22.Y1": "Y1 год Y−1 в обучении", "T3c11.E22": "E22 равные веса бумаг", "T3c11.Q22": "Q22 цель QLIKE", "T3c11.M22": "M22 = MON (повторная регистрация)",
       "T3c11.ME22": "ME22", "T3c11.MQ22": "MQ22", "T3c11.EQ22": "EQ22", "T3c11.MEQ22": "MEQ22", "T3c12.F22": "F22 23 признака", "T3c13.L1": "L1 свой прогноз h5 признаком",
       "T3c13.L2": "L2 свой h5 с разрывом"}


def load(i: str, D: pd.DataFrame):
    s0 = T3 + f"{i}.h22.s0.parquet"
    rels = [s0] if (M.ROOT / s0).exists() or (M.EXT / s0).exists() else [T3 + f"{i}.h22.s{s}.parquet" for s in M.SEEDS]
    rels = [r for r in rels if (M.ROOT / r).exists() or (M.EXT / r).exists()]
    if not rels:
        return None, 0
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    fr = []
    for r in rels:
        d = pd.read_parquet(M.src(r))
        if pd.to_datetime(d["date"]).max() > pd.Timestamp("2021-11-30"):
            raise SystemExit(f"отказ: {r} — дата позже 30.11.2021 (не dev-ряд h22)")
        fr.append(np.log(d.set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()))
    lf = np.mean(fr, axis=0)
    return (np.exp(lf) if np.isfinite(lf).all() else None), len(rels)


def layers(C, D, v: np.ndarray):
    g5, a2 = np.nan_to_num(D["g504"].to_numpy(), nan=0.0), D["m252"].to_numpy()
    k = C.pit(lambda kk: np.maximum(v, kk * g5), M.GK)
    Dv = D.assign(_v=v)
    w = C.pit(lambda ww: M.xs(Dv, a2, ww, "_v"), M.GW)
    x = M.xs(Dv, a2, w, "_v")
    k2 = C.pit(lambda kk: np.maximum(x, kk * g5), M.GK)
    return np.maximum(v, k * g5), np.maximum(x, k2 * g5)


def table() -> pd.DataFrame:
    D = M.frame()
    C = M.Ctx(D)
    f = D["f"].to_numpy()
    f_pol, f_sp = layers(C, D, f)
    rows = []
    series = [("T3c3.F3", "база: без ранней остановки", f, 1)] + [(i, nm) + load(i, D) for i, nm in IDS.items()] + \
             [("GRU", "сырой ряд GRU", D["gru"].to_numpy(), 1), ("HARJ", "сырой ряд HAR-J FINAL", D["harj"].to_numpy(), 1)]
    for i, nm, v, n in series:
        if v is None:
            rows.append({"ряд": i, "что": nm, "файлов": n})
            continue
        e = np.log(D["rv"] / v)
        a, b = layers(C, D, v)
        r0, r1, r2 = C.row(i, v, "сохранённый ряд"), C.row(i, a, "PIT", base=f_pol), C.row(i, b, "PIT", base=f_sp)
        r3 = C.row(i, b, "PIT")
        rows.append({"ряд": i, "что": nm, "файлов": n, "bias_ln(RV/F)": e.mean(), "var_e": e.var(), "M17_dev": r0["M17_dev"], "эффект_к_F3_%": r0["эффект_%"],
                     "M17_с_полом": r1["M17_dev"], "эффект_к_F3+пол_%": r1["эффект_%"], "p_к_F3+пол": r1["DM_NW_p1"],
                     "M17_срез→пол": r2["M17_dev"], "эффект_к_F3+срез→пол_%": r2["эффект_%"], "лет_лучше": r2["лет_лучше"], "худший_год_%": r2["худший_год_%"],
                     "бумаг_лучше": r2["бумаг_лучше"], "p_к_F3+срез→пол": r2["DM_NW_p1"],
                     "ряд+срез→пол_к_F3_%": r3["эффект_%"], "лет_лучше_к_F3": r3["лет_лучше"], "худший_год_к_F3_%": r3["худший_год_%"], "p_к_F3": r3["DM_NW_p1"]})
    T = pd.DataFrame(rows)
    ok = T["M17_dev"].notna()
    T.attrs["corr"] = float(np.corrcoef(T.loc[ok, "bias_ln(RV/F)"], T.loc[ok, "M17_dev"])[0, 1])
    return T


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print("использование: diag_ryady.py --write | --check")
        return 2
    T = table()
    p = HERE / "D8_ryady.csv"
    print(f"рядов {int(T['M17_dev'].notna().sum())} из {len(T)}; корреляция bias и М17 dev по рядам {T.attrs['corr']:+.3f}")
    if a == ["--write"]:
        T.to_csv(p, index=False, float_format="%.6f")
        print("write: OK")
        return 0
    old = pd.read_csv(p)
    new = pd.read_csv(pd.io.common.StringIO(T.to_csv(index=False, float_format="%.6f")))
    bad = [] if list(old.columns) == list(new.columns) and len(old) == len(new) else ["форма"]
    if not bad:
        for c in old.columns:
            if pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(old[c]):
                if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                    bad.append(c)
            elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
                bad.append(c)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
