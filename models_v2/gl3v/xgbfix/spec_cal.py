"""Дополнение 04.12 (круг 2), после счёта: уравнивание калибровки в сравнении «исходная против текущей» и окна «без 2022».
Чистые расчёты по кадрам (date, ticker, rv, f) и таблице t⁺ (панель режется по дате прогноза ≤ 31.12.2025 при чтении — `spec_series.tp_of`); файлов не читают.
Калибровка — проектная: `t2s4.sel.final_frames` → `kal.calc.calibrate` (множитель по закрытым парам t⁺ ≤ d), правило выбора (24) — `kal.evalu.accepted/choose`
на строгом dev (дата цели t⁺ ≤ 31.12.2021). Окно dev здесь строится по t⁺ этой же обрезанной панели (проектное `m17_extra.strict` читает панель целиком).
Одно определение метрик (Д7): М17 и D1 — `spec_calc.totals`, DM — `spec_calc.dm_row` (`stat.core.dm_m17`), Холм — `common.stats.holm` с m = число горизонтов (3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.common.m17_table import TOL_EQ, WINDOWS
from models_v2.gl3v.common.stats import holm
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import sel
from . import spec_calc as C

DEV_END = pd.Timestamp("2021-12-31")
M_H = 3  # семейство Холма: три горизонта внутри каждого вида сравнения и окна
YEARS_NO2022 = tuple(y for y in C.YEARS if y != 2022)
WIN_ALL = dict(C.WINDOWS)  # full, 2022-2025, 2019


def with_tp(frames: list, tp: pd.DataFrame, h: int) -> list:
    """Кадры с t⁺ из обрезанной панели (`spec_calc.attach_tp`: NaT допустим только у последних h строк бумаги)."""
    return [C.attach_tp(f, tp, h) for f in frames]


def calibrated(raw: list, kl: str, h: int) -> list:
    """Кадры с калибровкой проекта `kl` (KL0 — исходные) по закрытым парам t⁺ ≤ d; столбцы date, ticker, rv, f."""
    return sel.final_frames(raw, kl, f"SPEC{h}", h)


def dev_window(L: pd.DataFrame, tp: pd.DataFrame) -> pd.DataFrame:
    """Строгое dev: дата цели t⁺ ≤ 31.12.2021, rv > 0, год даты прогноза ≥ 2017 (как `m17_extra.strict_keys`, но по обрезанной панели)."""
    m = L.merge(tp[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")
    keep = ((m["rv"] > 0) & (m["year"] >= 2017) & (m["tp"] <= DEV_END)).to_numpy()
    return L[keep].reset_index(drop=True)


def check_dev(L: pd.DataFrame, h: int, tp: pd.DataFrame) -> dict:
    """Показатели строгого dev для правила (24) — те же, что `kal.evalu.check(L, h, "dev")` (сверяется тестом)."""
    years = WINDOWS["dev"]
    Lw = dev_window(L, tp)
    r = m17.robust(Lw, ["a", "b"], years, base="b", tol=TOL_EQ)
    a, b = r["a"]["m17"], r["b"]["m17"]
    out = {"window": "dev", "n_rows": int(Lw["year"].isin(years).sum()), "M17": a, "M17_KL0": b, "rel_pct": (1.0 - a / b) * 100.0,
           "D1": float(evalq.d1(Lw, ["a"], years)["a"]), "D1_KL0": float(evalq.d1(Lw, ["b"], years)["b"]),
           "n_impr": r["a"]["n_impr"], "n_worse": r["a"]["n_worse"], "n_eq": r["a"]["n_eq"], "years_better": evalu.years_better(Lw, years)}
    return out | {f"dm_{k}": v for k, v in evalu.contrast_p(Lw, h, years).items()}


def rule_pick(raw: list, h: int, tp: pd.DataFrame) -> tuple:
    """Правило (24) на самом ряде (толкования (24), (37)): (выбранный вариант | KL0, строки по вариантам на dev с `accepted`)."""
    rows = [{"variant": v} | check_dev(evalu.pair_L(raw, sel.calibrated(raw, v, f"SPEC{h}", h)), h, tp) for v in sel.VARIANTS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    return evalu.choose({r["variant"]: r for r in rows}), rows


def holm_groups(df: pd.DataFrame, keys: list, m: int = M_H) -> pd.Series:
    """Холм с числом гипотез семейства m (по умолчанию 3 горизонта) внутри групп `keys`; строка без конечного p_one — NaN."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(keys, sort=False):
        ok = g[np.isfinite(g["p_one"])]
        if len(ok):
            out.loc[ok.index] = holm(ok["p_one"].to_numpy(float), m)
    return out


def series_row(h: int, row_id: str, label: str, kl: str, sid: str, frames: list) -> dict:
    """Строка таблицы рядов: D1 и М17 full, М17 2019 и 2022–2025 на собственных строках ряда."""
    L = C.own_L(frames)
    a = C.totals(L)
    return {"h": h, "row_id": row_id, "label": label, "kl": kl, "series_id": sid, "n_rows": a["n_rows"], "D1_full": a["D1"], "M17_full": a["M17"],
            "M17_2019": C.totals(L, (2019,))["M17"], "M17_2022_2025": C.totals(L, WIN_ALL["2022-2025"])["M17"]}


def pair_row(h: int, cmp_id: str, a_id: str, b_id: str, kls: dict, fa: list, fb: list, w: str, yrs) -> dict:
    """Строка сравнения a (текущая) против b (исходная) на общих строках: разница %, DM, p трёх видов."""
    d = C.dm_row(C.pair_L(fa, fb), h, yrs)
    return {"h": h, "cmp_id": cmp_id, "a_row": a_id, "b_row": b_id, "a_kl": kls[a_id], "b_kl": kls[b_id], "same_kl": "да" if kls[a_id] == kls[b_id] else "нет",
            "window": w, "n_rows": d["n_rows"], "T": d["T"], "m17_a": d["m17_x"], "m17_b": d["m17_base"], "rel_pct": d["rel_pct"], "dm_hln": d["dm_hln"],
            "p_one": d["p_one"], "p_rev": d["p_rev"], "p_two": d["p_two"]}


CMP = (("cur_vs_orig_raw", "cur", "orig_raw"), ("cur_vs_orig_kl1", "cur", "orig_kl1"), ("cur_vs_orig_rule", "cur", "orig_rule"), ("curraw_vs_origraw", "cur_raw", "orig_raw"))


def share_of_raw(df: pd.DataFrame) -> pd.Series:
    """Доля разницы «текущая к исходной без КЛ», которая остаётся при калибровке исходной: 100·rel_pct / rel_pct(cur_vs_orig_raw той же h и окна);
    NaN у остальных видов и там, где знак разницы меняется (доля тогда не определена содержательно)."""
    base = df[df["cmp_id"] == "cur_vs_orig_raw"].set_index(["h", "window"])["rel_pct"]
    den = np.array([base.get(k, np.nan) for k in zip(df["h"], df["window"])], float)
    num = df["rel_pct"].to_numpy(float)
    ok = df["cmp_id"].isin(["cur_vs_orig_kl1", "cur_vs_orig_rule"]).to_numpy() & (np.sign(num) == np.sign(den))
    return pd.Series(np.where(ok, 100.0 * num / den, np.nan), index=df.index)


def calibration_tables(h: int, printed: list, cur: list, cur_raw: list, cur_id: str, cur_kl: str, tp: pd.DataFrame) -> tuple:
    """Таблицы рядов и сравнений для горизонта h: исходная без КЛ / с КЛ1 / с КЛ по правилу (24); текущая и текущая без КЛ. Возвращает (строки рядов, строки сравнений, строки правила)."""
    raw = with_tp(printed, tp, h)
    pick, dev_rows = rule_pick(raw, h, tp)
    fr ={"orig_raw": calibrated(raw, "KL0", h), "orig_kl1": calibrated(raw, "KL1", h), "orig_rule": calibrated(raw, pick, h), "cur": cur, "cur_raw": cur_raw}
    kls = {"orig_raw": "KL0", "orig_kl1": "KL1", "orig_rule": pick, "cur": cur_kl, "cur_raw": "KL0"}
    names = {"orig_raw": "исходная без КЛ", "orig_kl1": "исходная + КЛ1", "orig_rule": f"исходная + КЛ по правилу (24): {pick}", "cur": "текущая (с её КЛ)", "cur_raw": "текущая без КЛ"}
    sid = {"orig_raw": f"xgboost_h{h}_annual.parquet", "orig_kl1": f"xgboost_h{h}_annual.parquet", "orig_rule": f"xgboost_h{h}_annual.parquet", "cur": cur_id, "cur_raw": cur_id}
    recal = C.totals(C.own_L(calibrated(with_tp(cur_raw, tp, h), cur_kl, h)))["M17"]  # текущая из сырого ряда проектной КЛ на обрезанной панели — сверка с рядом версии
    rows = [series_row(h, k, names[k], kls[k], sid[k], fr[k]) | {"dev_pick": pick if k == "orig_rule" else "", "recal_diff": abs(recal - C.totals(C.own_L(cur))["M17"]) if k == "cur" else np.nan} for k in names]
    cmp = [pair_row(h, c, a, b, kls, fr[a], fr[b], w, y) for c, a, b in CMP for w, y in WIN_ALL.items()]
    dev = [{"h": h, "variant": r["variant"], "accepted": "да" if r["accepted"] else "нет", "selected": "да" if r["variant"] == pick else "нет", "M17_dev": r["M17"], "M17_dev_KL0": r["M17_KL0"],
            "rel_pct_dev": r["rel_pct"], "years_better": r["years_better"], "dm_p1": r["dm_p1"]} for r in dev_rows]
    return rows, cmp, dev


def window_row(h: int, spec: str, spec_id: str, fa: list, fb: list, w: str, yrs, base_id: str) -> dict:
    """Строка «окно против HAR-J (точная R14)»: разница %, DM, p; окно с дырой (без 2022) — пометка."""
    d = C.dm_row(C.pair_L(fa, fb), h, yrs)
    return {"spec": spec, "spec_id": spec_id, "h": h, "base_id": base_id, "window": w, "n_rows": d["n_rows"], "T": d["T"], "lag": d["lag"], "m17_x": d["m17_x"], "m17_base": d["m17_base"],
            "rel_pct": d["rel_pct"], "dm_hln": d["dm_hln"], "p_one": d["p_one"], "p_rev": d["p_rev"], "p_two": d["p_two"],
            "note": "ряд с дырой (2022 исключён), DM приближённый" if w == "без 2022" else ""}


WIN_HARJ = {"full": C.YEARS, "без 2022": YEARS_NO2022, "2022-2025": WIN_ALL["2022-2025"], "2023-2025": (2023, 2024, 2025)}
