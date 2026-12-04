"""П. 3 листа В6-H22R3: что в шуме одного дня цели предсказуемо по дате. Оракулы типа даты (верхняя граница всех календарных поправок вместе). Только dev.

«Оракул типа даты»: строки разбиты на ячейки по типу даты цели; в ячейке прогноз умножается на (среднее RV/F ячейки) / (среднее RV/F всех строк) —
лучший по QLIKE относительный множитель типа, посчитанный по всему dev с будущим (это верхняя граница, не прогноз). Рядом — та же оценка «без своего года»
(множитель ячейки по четырём другим годам): честнее, но тоже не PIT. Для сравнения — оракул даты (общий множитель на каждую дату цели: это уже не календарь,
а рыночный уровень дня) и доля дисперсии ошибки ln(RV/F), объясняемая типом даты.

E7_orakul — оракулы над S4 и над ансамблем. E8_itog — честные PIT-сочетания (K1, календарь событий) к S4, к ансамблю и к F3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r3_lib as R

L, M, DP = R.L, R.M, R.DP
NOTE_MON = "full MON просмотрен ранее (docs/otchety/gl3v/T4/K3/K3_CMP.md)"


def cells(*labels) -> np.ndarray:
    """Номер ячейки по сочетанию меток."""
    s = pd.Series(["|".join(map(str, t)) for t in zip(*labels)])
    return s.astype("category").cat.codes.to_numpy()


def oracle_in(D, b: np.ndarray, cell: np.ndarray) -> np.ndarray:
    r = pd.Series((D["rv"] / b).to_numpy())
    return b * (r.groupby(cell).transform("mean") / r.mean()).to_numpy()


def oracle_loyo(D, b: np.ndarray, cell: np.ndarray, minn: int = 5) -> np.ndarray:
    """Множитель ячейки по остальным годам (год = год даты цели); ячейка с < minn строк в остальных годах — множитель 1."""
    r, yr = (D["rv"] / b).to_numpy(), pd.DatetimeIndex(D["tp"]).year.to_numpy()
    out = np.array(b, float)
    for y in np.unique(yr):
        te, tr = yr == y, yr != y
        g = pd.DataFrame({"c": cell[tr], "r": r[tr]}).groupby("c")["r"].agg(["mean", "size"])
        mult = (g["mean"] / r[tr].mean()).where(g["size"] >= minn, 1.0)
        out[te] = b[te] * pd.Series(cell[te]).map(mult).fillna(1.0).to_numpy()
    return out


def r2_cells(D, b: np.ndarray, cell: np.ndarray) -> float:
    """Доля дисперсии ошибки ln(RV/F), объясняемая средними по ячейкам, %."""
    e = pd.Series(np.log(D["rv"].to_numpy() / b))
    return float(100 * (1 - ((e - e.groupby(cell).transform("mean")) ** 2).sum() / ((e - e.mean()) ** 2).sum()))


def t_orakul(D, C, Z: pd.DataFrame, mk: dict, gs: np.ndarray) -> pd.DataFrame:
    tp = pd.DatetimeIndex(D["tp"])
    gap = gs > 0
    g3 = np.where(gap, "gap", np.where(mk["t⁺ = гэп − 1 сессия"], "m1", np.where(mk["t⁺ = гэп + 1 сессия"], "p1", "0")))
    s4c = DP.cal_cat(tp)
    ev = Z.reindex(tp).to_numpy(bool)
    evc = cells(*[ev[:, j] for j in range(ev.shape[1])])
    sets = (("день дивидендного гэпа (2 ячейки)", cells(gap)), ("гэп и ± 1 сессия (4 ячейки)", cells(g3)), ("категории, уже взятые в S4: день недели, суббота, экспирации", cells(s4c)),
            ("новые события на дату цели (ЦБ, ФРС, CPI, IMOEX, FORTS, год, месяц, праздники)", evc), ("все календарные типы вместе: гэп ± 1 × категории S4 × новые события", cells(g3, s4c, evc)),
            ("календарный месяц даты цели (сезон)", cells(tp.month)), ("месяц × день недели × гэп", cells(tp.month, tp.dayofweek, gap)))
    rows = []
    add = lambda *a, **k: rows.append(R.row(C, *a, **k))  # noqa: E731
    for base in ("s4", "ens"):
        b = D[base].to_numpy()
        add("оракул: потеря строк дня гэпа = 0", np.where(gap, D["rv"].to_numpy(), b), base, "оракул", note=f"строк {int(gap.sum())}")
        for nm, c in sets:
            k = len(np.unique(c))
            add(f"оракул типа даты: {nm}", oracle_in(D, b, c), base, "оракул (весь dev)", note=f"ячеек {k}; доля дисперсии ошибки ln(RV/F), объясняемая типом: {r2_cells(D, b, c):.2f} %")
            add(f"то же без своего года: {nm}", oracle_loyo(D, b, c), base, "оценка без своего года (не PIT)", note=f"ячеек {k}")
        cd = cells(tp)
        add("оракул даты: общий множитель на каждую дату цели (не календарь — рыночный уровень дня)", oracle_in(D, b, cd), base, "оракул (весь dev)",
            note=f"дат {len(np.unique(cd))}; доля дисперсии ошибки, общая по дате: {r2_cells(D, b, cd):.2f} %")
        add("оракул даты поверх K1", oracle_in(D, b + gs, cd), base, "оракул (весь dev)")
    return pd.DataFrame(rows)


def t_itog(D, C, gs: np.ndarray, sh_all: np.ndarray) -> pd.DataFrame:
    rows = []
    add = lambda *a, **k: rows.append(R.row(C, *a, **k))  # noqa: E731
    s4, en = D["s4"].to_numpy(), D["ens"].to_numpy()
    ev = np.exp(0.5 * sh_all)
    for name, f, sd in (("S4 + K1", s4 + gs, lambda c: D[c].to_numpy() + gs), ("S4 + K1 + календарь событий (γ = 0,5)", s4 * ev + gs, lambda c: D[c].to_numpy() * ev + gs)):
        add(name + " — к S4", f, "s4", "PIT", seeds=sd)
        add(name + " — к ансамблю без K1 (сколько остаётся до ансамбля)", f, "ens", "PIT")
        add(name + " — к F3", f, "f", "PIT")
    for name, f, sd in (("ансамбль + K1", en + gs, lambda c: D[c].to_numpy() + gs), ("ансамбль + K1 + календарь событий (γ = 0,5)", en * ev + gs, lambda c: D[c].to_numpy() * ev + gs)):
        add(name + " — к ансамблю", f, "ens", "PIT", seeds=sd, note=NOTE_MON)
        add(name + " — к S4", f, "s4", "PIT", note=NOTE_MON)
        add(name + " — к F3", f, "f", "PIT", note=NOTE_MON)
        add(name + " — к S4 + K1 (ансамбль против одиночной модели при равном K1)", f, s4 + gs, "PIT", note=NOTE_MON)
    return pd.DataFrame(rows)


def build(D, C, Z, mk, gs, sh_all) -> dict:
    return {"E7_orakul.csv": t_orakul(D, C, Z, mk, gs), "E8_itog.csv": t_itog(D, C, gs, sh_all)}
