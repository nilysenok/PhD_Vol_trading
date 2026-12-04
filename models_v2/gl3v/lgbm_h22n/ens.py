"""Ансамбль из трёх членов (F3, MON, новый) с равным весом ⅓ в лог-шкале под слоями ENS (срез → пол → потолок → календарь, PIT) против ENS; условия карточек H22-29…31.

Слои и среда — `lgbm_h22c.env.Env` (импорт без правки). Вес нового члена 0 даёт ENS (F3 × MON ½) побитно. Контроль — третий член = копия MON (вес MON ⅔).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22c.env import Env, _ql, gmix

CARD = {"H29": "H22-29", "H30": "H22-30", "H31": "H22-31"}
EXCESS_MIN = 1.0  # (ж): превышение контроля «копия MON», п. п.
BASE = "ENS.ALL"


def ens3(f3, mon, x, w: float) -> np.ndarray:
    """pre: w = 0 — ENS (F3 × MON ½, побитно); w = ⅓ — равный вес ⅓ в лог-шкале; иначе (1 − w)/2 на F3 и MON, w на x."""
    if w == 0.0:
        return gmix(np.asarray(f3, float), np.asarray(mon, float), 0.5)
    a, b, c = np.log(np.asarray(f3, float)), np.log(np.asarray(mon, float)), np.log(np.asarray(x, float))
    return np.exp((a + b + c) / 3.0) if abs(w - 1 / 3) < 1e-15 else np.exp((1 - w) / 2 * (a + b) + w * c)


def layered(e: Env, pre: np.ndarray) -> np.ndarray:
    """Слои ENS: срез → пол (H22A), потолок, календарь (H22C); календарь включён, как у ENS."""
    return e.layers4(e.s3(pre), True)


def align(D: pd.DataFrame, fr: pd.DataFrame) -> np.ndarray:
    """Ряд члена на ключах кадра dev; ключи и факт RV обязаны совпасть."""
    s = fr.set_index(["date", "ticker"])
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    f, rv = s["f"].reindex(idx).to_numpy(), s["rv"].reindex(idx).to_numpy()
    if np.isnan(rv).any() or not np.allclose(rv, D["rv"].to_numpy(), rtol=1e-12):
        raise SystemExit("отказ: ключи или факт RV ряда члена не совпали с кадром dev")
    return f


def geo(arrs: list) -> np.ndarray:
    return np.exp(np.mean([np.log(a) for a in arrs], axis=0))


def add_series(e: Env, S: dict, name: str, x: np.ndarray, xs: dict, w: float) -> None:
    """S[name.pre], S[name.ALL] и по зёрнам S[name.ALL.s]; зерно: (N_s · m_s · x_s)^⅓."""
    D = e.D
    S[f"{name}.pre"] = ens3(D["f3"].to_numpy(), D["mon"].to_numpy(), x, w)
    S[f"{name}.ALL"] = layered(e, S[f"{name}.pre"])
    for s in SEEDS:
        S[f"{name}.ALL.{s}"] = layered(e, ens3(D[f"n{s}"].to_numpy(), D[f"m{s}"].to_numpy(), xs[s], w))


def masks(D: pd.DataFrame) -> dict:
    """Окна «без»: без 2020 года (дата прогноза); без 2020-02…04 (дата цели t⁺)."""
    return {"no2020": (D["date"].dt.year != 2020).to_numpy(), "no2004": ((D["tp"] < "2020-02-01") | (D["tp"] > "2020-04-30")).to_numpy()}


def own_m17(D: pd.DataFrame, f: np.ndarray) -> float:
    return float(pd.Series(_ql(D["rv"], f)).groupby(D["ticker"].to_numpy()).mean().mean())


def err_corr(D: pd.DataFrame, f: np.ndarray, pre_ens: np.ndarray) -> float:
    """Пирсон ln(RV / f) с ln(RV / pre ENS) по строкам dev."""
    rv = D["rv"].to_numpy(float)
    return float(np.corrcoef(np.log(rv / f), np.log(rv / pre_ens))[0, 1])


def judge(e: Env, S: dict, name: str, x: np.ndarray, ctl_gain: float | None) -> tuple:
    """(строка таблицы, строки условий) для члена name; ctl_gain — эффект контроля «копия MON» (None — сама строка контроля)."""
    D, mk, cand = e.D, masks(e.D), f"{name}.ALL"
    m = W.met(D, S, BASE, cand)
    c = V.conditions(m)
    no = {k: e.sub_eff(S[cand], S[BASE], v) for k, v in mk.items()}
    ex = None if ctl_gain is None else m["gain_pct"] - ctl_gain
    cond = {**{k: bool(v) for k, v in c.items()}, "е": no["no2020"] > 0, "ж": None if ex is None else ex >= EXCESS_MIN}
    row = {"id": name, "карточка": CARD.get(name, "контроль"), "M17_ряд_члена": own_m17(D, x), "корр_ошибок_с_ENS_до_слоёв": err_corr(D, x, S["ENS.pre"]), "M17_ENS": m["m17_base"], "M17_ансамбль": m["m17_cand"],
           "эффект_%": m["gain_pct"], **{f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])}, "лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"],
           "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"], **{f"зерно_{s}_%": g for s, g in zip(SEEDS, m["seed_gains"])}, "без_2020-02…04_%": no["no2004"], "без_2020_%": no["no2020"],
           "контроль_копия_MON_%": ctl_gain if ctl_gain is not None else m["gain_pct"], "сверх_контроля_п.п.": ex if ex is not None else 0.0,
           "условия": " ".join(f"({k}){'да' if v else 'нет' if v is False else 'н/п'}" for k, v in cond.items()),
           "итог": "—" if ex is None else ("принята" if all(cond.values()) else "член не берётся")}
    spec = (("а", f"{m['gain_pct']:+.2f} %", "≥ 1,0 %"), ("б", f"{m['years_better']} лет, худший {m['worst_year_pct']:+.2f} %", "≥ 3 лет и ≥ −5 %"), ("в", f"{m['tickers_better']} бумаг", "≥ 10"),
            ("г", f"p {m['dm_nw_p1']:.3f}", "< 0,10"), ("д", " / ".join(f"{g:+.2f}" for g in m["seed_gains"]), "плюс на каждом из трёх зёрен"),
            ("е", f"{no['no2020']:+.2f} %", "> 0"), ("ж", "—" if ex is None else f"{ex:+.2f} п. п.", "≥ 1,0 п. п."))
    vr = [{"карточка": CARD.get(name, "контроль"), "id": name, "условие": f"({k})", "значение": v, "порог": th, "выполнено": "да" if cond[k] else "нет" if cond[k] is False else "н/п"} for k, v, th in spec]
    return row, vr


def nonfinite(name: str, x: np.ndarray) -> tuple:
    """Строки для члена с нечисловым прогнозом: слои не считаются, член не берётся."""
    n = int((~np.isfinite(x)).sum())
    return {"id": name, "карточка": CARD[name], "условия": f"нечисловой прогноз: {n} строк", "итог": "член не берётся"}, [
        {"карточка": CARD[name], "id": name, "условие": "конечность прогноза", "значение": f"{n} нечисловых строк", "порог": "0", "выполнено": "нет"}]
