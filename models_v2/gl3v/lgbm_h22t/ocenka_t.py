"""Оценка листа под слоями ENS.K: ряды «сама по себе» (X под слоями срез → пол → потолок → календарь PIT) и «членом ансамбля» (равный вес ⅓ в лог-шкале с F3 и MON), условия R2 и контроль «чужой бумаги».

Базы: ENS.K (F3 × MON ½ под слоями, М17 dev 0,434424) и «база с исключением» ENSx (F3x × MONx ½). Слои, среда и метрики R2 — закрытые `lgbm_h22c` / `lgbm_h22a` / `lgbm_h22n.ens` (импорт без правки).
Файлов не пишет (запись и сверка — `tablicy_t`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22n import ens
from models_v2.gl3v.lgbm_h22t import mir_t, rjady
from models_v2.gl3v.lgbm_h22t import reglam as rg

CARD = {"H40": "H22-40", "H41": "H22-41", "H42": "H22-42"}
BASE = "ENS.ALL"
HALF = 0.5  # контроль: эффект меньше этой доли эффекта кандидата


def add(e, S: dict, name: str, pre: np.ndarray, pre_s: dict) -> None:
    """S[name.pre], S[name.ALL] (слои над pre) и по зёрнам S[name.ALL.s]."""
    S[f"{name}.pre"], S[f"{name}.ALL"] = pre, ens.layered(e, pre)
    for s in rg.SEEDS:
        S[f"{name}.ALL.{s}"] = ens.layered(e, pre_s[s])


def geo_frames(D: pd.DataFrame, frames: dict, col: str = "f") -> tuple:
    """(ряд по зёрнам на ключах кадра dev, геометрическое среднее зёрен); ключи и факт RV обязаны совпасть."""
    xs = {s: ens.align(D, fr.assign(f=fr[col])[["date", "ticker", "rv", "f"]]) for s, fr in frames.items()}
    return xs, ens.geo(list(xs.values()))


def variants(D: pd.DataFrame, x, xs, f3, mon, f3s, mons) -> dict:
    """{«сама»: (pre, pre по зёрнам), «членом»: ...} для ряда члена x при заданных F3 и MON."""
    return {"solo": (x, xs), "mem": (ens.ens3(f3, mon, x, 1 / 3), {s: ens.ens3(f3s[s], mons[s], xs[s], 1 / 3) for s in rg.SEEDS})}


def judge(e, S: dict, rid: str, cand: str, base: str, raw: np.ndarray, ctrl: float | None) -> tuple:
    """(строка таблицы, строки условий): R2 (а)–(д), (е) плюс без 2020 года, контроль «чужой бумаги» < ½ эффекта (ctrl — эффект контрольной строки; None — строка контроля / базы)."""
    D, key = e.D, f"{cand}.ALL"
    m = W.met(D, S, base, key)
    c = V.conditions(m)
    no = {k: e.sub_eff(S[key], S[base], v) for k, v in ens.masks(D).items()}
    cond = {**{k: bool(v) for k, v in c.items()}, "е": no["no2020"] > 0, "к": None if ctrl is None else bool(m["gain_pct"] > 0 and ctrl < HALF * m["gain_pct"])}
    row = {"id": rid, "M17_ряд_члена": ens.own_m17(D, raw), "корр_ошибок_с_ENS_до_слоёв": ens.err_corr(D, raw, S["ENS.pre"]), "M17_база": m["m17_base"], "M17_под_слоями": m["m17_cand"], "эффект_%": m["gain_pct"],
           **{f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])}, "лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"],
           **{f"зерно_{s}_%": g for s, g in zip(rg.SEEDS, m["seed_gains"])}, "без_2020-02…04_%": no["no2004"], "без_2020_%": no["no2020"], "контроль_%": float("nan") if ctrl is None else ctrl,
           "условия": " ".join(f"({k}){'да' if v else 'нет' if v is False else 'н/п'}" for k, v in cond.items()), "итог": "—" if ctrl is None else ("принята" if all(cond.values()) else "не принята")}
    spec = (("а", f"{m['gain_pct']:+.2f} %", "≥ 1,0 %"), ("б", f"{m['years_better']} лет, худший {m['worst_year_pct']:+.2f} %", "≥ 3 лет и ≥ −5 %"), ("в", f"{m['tickers_better']} бумаг", "≥ 10"),
            ("г", f"p {m['dm_nw_p1']:.3f}", "< 0,10"), ("д", " / ".join(f"{g:+.2f}" for g in m["seed_gains"]), "плюс на каждом зерне"), ("е", f"{no['no2020']:+.2f} %", "> 0"),
            ("к", "—" if ctrl is None else f"{ctrl:+.2f} %", "< ½ эффекта"))
    vr = [{"id": rid, "условие": f"({k})", "значение": v, "порог": th, "выполнено": "да" if cond[k] else "нет" if cond[k] is False else "н/п"} for k, v, th in spec]
    return row, vr


def verdict_of(rows: list, kind: str) -> str:
    """Ступень принята, если любая из строк «сама» / «членом» (к ENS.K) выполняет все условия."""
    ok = [r["id"] for r in rows if r["id"].startswith(f"{CARD[kind]}|") and r["id"].split("|")[1] in ("сама", "членом") and r["итог"] == "принята"]
    return "принята по " + ", ".join(i.split("|")[1] for i in ok) if ok else "не принята"


def world(root, out=rjady.OUT) -> dict:
    """Среда, база, общие модели и ряды всех строк листа. Возвращает {e, S, rows, verdict, raw, kinds}."""
    log: list = []
    e, f_base, S = mir_t.build_env(root, log)
    D = e.D
    f3, mon = D["f3"].to_numpy(), D["mon"].to_numpy()
    f3s, mons = {s: D[f"n{s}"].to_numpy() for s in rg.SEEDS}, {s: D[f"m{s}"].to_numpy() for s in rg.SEEDS}
    fx, mx = rjady.load_kind("F3x", root, out)[0], rjady.load_kind("MONx", root, out)[0]
    f3xs, f3x = geo_frames(D, fx)
    monxs, monx = geo_frames(D, mx)
    add(e, S, "ENSx", ens.ens3(f3x, monx, monx, 0.0), {s: ens.ens3(f3xs[s], monxs[s], monxs[s], 0.0) for s in rg.SEEDS})
    rows, vr, raw = [], [], {"F3x": f3x, "MONx": monx, "F3": f3, "MON": mon}
    for rid, nm, x, xs in (("F3 общая (без исключения)", "F3g", f3, f3s), ("F3x общая с исключением IRAO", "F3xg", f3x, f3xs), ("MONx общая с исключением IRAO", "MONxg", monx, monxs)):
        add(e, S, f"{nm}.solo", x, xs)
        r, v = judge(e, S, f"сравнение|{rid}|сама", f"{nm}.solo", BASE, x, None)
        rows, vr = rows + [r], vr + v
    r, v = judge(e, S, "база|ENSx (с исключением IRAO)|сама", "ENSx", BASE, ens.ens3(f3x, monx, monx, 0.0), None)
    rows, vr = rows + [r], vr + v
    for kind in rg.TICK:
        frames, _ = rjady.load_kind(kind, root, out)
        for tag, col in (("", "f"), ("a", "f_alien")):
            xs, x = geo_frames(D, frames, col)
            raw[kind + tag] = x
            for vn, (pre, pre_s) in variants(D, x, xs, f3, mon, f3s, mons).items():
                add(e, S, f"{kind}{tag}.{vn}", pre, pre_s)
            if tag == "":
                add(e, S, f"{kind}.memx", ens.ens3(f3x, monx, x, 1 / 3), {s: ens.ens3(f3xs[s], monxs[s], xs[s], 1 / 3) for s in rg.SEEDS})
        for vn, ru in (("solo", "сама"), ("mem", "членом")):
            cg = W.met(D, S, BASE, f"{kind}a.{vn}.ALL")["gain_pct"]
            r, v = judge(e, S, f"{CARD[kind]}|{ru}", f"{kind}.{vn}", BASE, raw[kind], cg)
            rc, vc = judge(e, S, f"{CARD[kind]}|контроль_{ru}", f"{kind}a.{vn}", BASE, raw[kind + "a"], None)
            rows, vr = rows + [r, rc], vr + v + vc
        r, v = judge(e, S, f"{CARD[kind]}|членом_база_с_исключением", f"{kind}.memx", "ENSx.ALL", raw[kind], None)
        rows, vr = rows + [r], vr + v
    for kind, card in CARD.items():
        v = verdict_of(rows, kind)
        for r in rows:
            r["вердикт_ступени"] = v if r["id"].startswith(card + "|") else r.get("вердикт_ступени", "")
    return {"e": e, "S": S, "rows": pd.DataFrame(rows), "verdict": pd.DataFrame(vr), "raw": raw, "reads": pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)}
