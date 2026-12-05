"""Счёт листа: база ENS.K (воспроизведение), ряды под слоями ENS.K («сама» и «членом» с весом ⅓), контроли, вердикты R2 (а)–(д), (е), (ж). Файлов не пишет (запись — `outputs`).

Кадр, слои и календарь — `lgbm_h22m.pipeline.build(..., "pit")` (тот же код, что у ENS.K); ряды и условия — функции `lgbm_h22n.ens`, `lgbm_h22c.verd`, `lgbm_h22a.verdict` (импорт без правки).
Условие (ж): каждый контроль даёт эффект меньше половины эффекта строки (та же вид-строка: «сама» против «сама»).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load, verdict as V
from models_v2.gl3v.lgbm_h22c import verd as WV
from models_v2.gl3v.lgbm_h22c.env import gmix
from models_v2.gl3v.lgbm_h22h import har, members as M, store
from models_v2.gl3v.lgbm_h22m import pipeline, window as W
from models_v2.gl3v.lgbm_h22n import ens as E, panel

SEEDS = load.SEEDS
M17_BASE, TOL = 0.434424, 5e-7
BASE_FILE = "data/regen/gl3v_lgbm/h22m/H22-11.ENS.K.h22.dev.parquet"  # dev-ряд ENS.K (в нём нет строк после 2021)
HALF = 0.5
# карточка → (ряд ступени, контроли, аналог без опоры для строки «сама»)
CARDS = {"H22-45": ("Fa", ("Fa_f", "Fa_c"), "F3x"), "H22-46": ("Mb", ("Mb_f",), "MONx"), "H22-47": ("Fc", ("Fc_f",), "F3x"), "H22-48": ("D", ("D_f",), None)}


def controls_ok(gain: float, cg: list) -> bool:
    """(ж): эффект строки положителен и каждый контроль строго меньше половины эффекта."""
    return bool(gain > 0 and len(cg) > 0 and all(g < HALF * gain for g in cg))


def layered(e, pre: np.ndarray) -> np.ndarray:
    """Слои ENS.K: срез → пол → потолок → календарь «на d» (календарь включён)."""
    return e.layers4(e.s3(pre), True)


def world(root, log: list) -> tuple:
    """(e, S, n_s): кадр dev ENS.K, ряды ENS.K и её зёрна, ряды зёрен NOES на кадре."""
    o = pipeline.build(str(root), W.DEV, W.CANDS["H22-11.ENS.K"], "pit", log)
    e = o["e"]
    D, S, n_s = e.D, {"ENS.K": np.asarray(o["f"], float)}, {}
    for s in SEEDS:
        n_s[s] = load.geo(str(root), [load.T3 + f"T3c3.NOES.h22.s{s}.parquet"], D)
        log.append({"file": load.T3 + f"T3c3.NOES.h22.s{s}.parquet"})
        S[f"ENS.K.{s}"] = layered(e, gmix(n_s[s], D[f"m{s}"].to_numpy(), 0.5))
    return e, S, n_s


def base_check(e, S: dict) -> dict:
    """Первая строка: М17 пересчитанной ENS.K, М17 сохранённого dev-ряда и max |Δ ln F| между ними (ключи обязаны совпасть)."""
    D, saved = e.D, pd.read_parquet(store.REPO / BASE_FILE)
    f = saved.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy()
    if np.isnan(f).any():
        raise SystemExit("отказ: ключи сохранённого ряда ENS.K не совпали с кадром")
    return {"m17_file": E.own_m17(D, f), "m17": E.own_m17(D, S["ENS.K"]), "dlnf": float(np.abs(np.log(S["ENS.K"]) - np.log(f)).max()), "rows": len(D), "max_tp": str(D["tp"].max().date())}


def add(e, S: dict, n_s: dict, name: str, x: np.ndarray, xs: dict, kind: str) -> None:
    """S[name.kind] и по зёрнам S[name.kind.s]: solo — ряд под слоями; member — F3, MON, ряд с весом ⅓ под слоями (F3, MON — сохранённые)."""
    D, key = e.D, f"{name}.{kind}"
    if kind == "solo":
        S[key] = layered(e, x)
        for s in SEEDS:
            S[f"{key}.{s}"] = layered(e, xs[s])
    else:
        S[key] = layered(e, E.ens3(D["f3"].to_numpy(), D["mon"].to_numpy(), x, 1 / 3))
        for s in SEEDS:
            S[f"{key}.{s}"] = layered(e, E.ens3(n_s[s], D[f"m{s}"].to_numpy(), xs[s], 1 / 3))


def judge(e, S: dict, key: str, ident: str, card: str, ctl: list | None, analog: str | None, base: str = "ENS.K") -> tuple:
    """(строка таблицы, строки условий) для ряда S[key] против базы (по умолчанию ENS.K). ctl — ключи контролей (None — строка без вердикта: контроль / справка)."""
    D = e.D
    m = WV.met(D, S, base, key) if f"{key}.{SEEDS[0]}" in S else WV.met(D, S, base, key, seeds=False)
    c, mk = V.conditions(m), E.masks(D)
    no = {k: e.sub_eff(S[key], S[base], v) for k, v in mk.items()}
    cg = [WV.met(D, S, base, k, seeds=False)["gain_pct"] for k in (ctl or [])]
    zh = None if not ctl else controls_ok(m["gain_pct"], cg)
    cond = {**{k: (None if v is None else bool(v)) for k, v in c.items()}, "е": bool(no["no2020"] > 0), "ж": zh}
    an = None if analog is None else V.metrics(D, S, analog, key)["gain_pct"]
    row = {"id": ident, "карточка": card, "база": base, "M17": m["m17_cand"], "эффект_%": m["gain_pct"], **{f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])}, "лет_лучше": m["years_better"],
           "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"], **{f"зерно_{s}_%": g for s, g in zip(SEEDS, m["seed_gains"] or [np.nan] * 3)},
           "без_2020-02…04_%": no["no2004"], "без_2020_%": no["no2020"], "контроли_%": "; ".join(f"{g:+.2f}" for g in cg) if cg else "", "к_аналогу_без_опоры_%": np.nan if an is None else an,
           "условия": " ".join(f"({k}){'да' if v else 'нет' if v is False else 'н/п'}" for k, v in cond.items()), "итог": ("принята" if all(cond.values()) else "не принята") if ctl else "—"}
    th = {"а": "≥ 1,0 %", "б": "≥ 3 лет и ≥ −5 %", "в": "≥ 10", "г": "< 0,10", "д": "плюс на каждом из трёх зёрен", "е": "> 0", "ж": "каждый контроль < ½ эффекта"}
    val = {"а": f"{m['gain_pct']:+.2f} %", "б": f"{m['years_better']} лет, худший {m['worst_year_pct']:+.2f} %", "в": f"{m['tickers_better']} бумаг", "г": f"p {m['dm_nw_p1']:.3f}",
           "д": " / ".join(f"{g:+.2f}" for g in m["seed_gains"]), "е": f"{no['no2020']:+.2f} %", "ж": ", ".join(f"{g:+.2f}" for g in cg) or "—"}
    vr = [{"карточка": card, "id": ident, "условие": f"({k})", "значение": val[k], "порог": th[k], "выполнено": "да" if v else "нет" if v is False else "н/п"} for k, v in cond.items()]
    return row, vr


def clean(e, S: dict, x: dict, xs: dict) -> tuple:
    """Справка ПОСЛЕ просмотра таблицы (↺, не критерий): рычаг в мире с исключением — в ансамбле F3x и MONx вместо сохранённых F3, MON, база ENS.Kx; ряды «сама» против аналога без опоры."""
    rows, verd = [], []
    for nm in ("Fa", "Mb", "Fc", "D", "Fa_f", "Mb_f", "Fc_f", "D_f", "Fa_c"):
        S[f"{nm}.memx"] = layered(e, E.ens3(x["F3x"], x["MONx"], x[nm], 1 / 3))
        for s in SEEDS:
            S[f"{nm}.memx.{s}"] = layered(e, E.ens3(xs["F3x"][s], xs["MONx"][s], xs[nm][s], 1 / 3))
        r, v = judge(e, S, f"{nm}.memx", f"{nm} членом (F3x, MONx, {nm})", "справка-x", None, None, "ENS.Kx")
        rows, verd = rows + [r], verd + v
    for nm, an in (("Fa", "F3x"), ("Fc", "F3x"), ("Mb", "MONx"), ("Fa_f", "F3x"), ("Mb_f", "MONx"), ("Fc_f", "F3x")):
        r, v = judge(e, S, f"{nm}.solo", f"{nm} сама против {an} сама", "справка-x", None, None, f"{an}.solo")
        rows, verd = rows + [r], verd + v
    return rows, verd


def build(root, out=store.OUT) -> dict:
    """Таблицы листа по готовым рядам (нет шага с текущим ключом — отказ)."""
    log: list = []
    e, S, n_s = world(root, log)
    D = e.D
    pr, _, y, _ = panel.build_matrix(root)
    excl = har.excluded(pr, har.read_pary())
    log += [{"file": panel.DISS_REL}, {"file": panel.PIT_REL}, {"file": "PARY.csv (ветка gl3-v-harj, sha " + har.PARY_SHA[:12] + ")"}]
    xs, x, metas = {}, {}, []
    for nm in M.SERIES:
        frames, ms = store.load_member(nm, root, out)
        metas += ms
        xs[nm] = {s: E.align(D, frames[s]) for s in SEEDS}
        x[nm] = E.geo(list(xs[nm].values()))
        if not np.isfinite(x[nm]).all() or not all(np.isfinite(v).all() for v in xs[nm].values()):
            raise SystemExit(f"отказ: нечисловой прогноз у ряда {nm} (разбор до причины, не фильтр)")
    for a, b, d in (("Fa", "Mb", "D"), ("Fa_f", "Mb_f", "D_f")):
        xs[d] = {s: E.geo([xs[a][s], xs[b][s]]) for s in SEEDS}
        x[d] = E.geo(list(xs[d].values()))
    har_f = E.align(D, M.har_series(pr, y, excl))
    S["ENS.Kx.solo"] = layered(e, gmix(x["F3x"], x["MONx"], 0.5))
    S["ENS.Kx"] = S["ENS.Kx.solo"]
    for s in SEEDS:
        S[f"ENS.Kx.{s}"] = layered(e, gmix(xs["F3x"][s], xs["MONx"][s], 0.5))
    for nm in ("F3x", "MONx"):
        add(e, S, n_s, nm, x[nm], xs[nm], "solo")
    add(e, S, n_s, "HAR", har_f, {s: har_f for s in SEEDS}, "solo")
    rows = [{"id": "ENS.K (воспроизведение)", "карточка": "база", "M17": E.own_m17(D, S["ENS.K"]), "итог": "база"}]
    r, v = judge(e, S, "ENS.Kx", "ENS.Kx (F3x × MONx ½, база с исключением пар IRAO)", "исключение", None, None)
    rows, verd = rows + [r], list(v)
    r, v = judge(e, S, "HAR.solo", "HAR сама (справка)", "справка", None, None)
    rows, verd = rows + [r], verd + v
    accept = {}
    for card, (cand, ctls, an) in CARDS.items():
        for nm in (cand,) + ctls:
            add(e, S, n_s, nm, x[nm], xs[nm], "solo")
            add(e, S, n_s, nm, x[nm], xs[nm], "member")
        accept[card] = False
        for kind in ("solo", "member"):
            analog = f"{an}.solo" if (an and kind == "solo") else "ENS.Kx"
            r, v = judge(e, S, f"{cand}.{kind}", f"{cand} {'сама' if kind == 'solo' else 'членом'}", card, [f"{c}.{kind}" for c in ctls], analog)
            rows, verd, accept[card] = rows + [r], verd + v, accept[card] or r["итог"] == "принята"
            for c in ctls:
                r2, v2 = judge(e, S, f"{c}.{kind}", f"контроль {c} {'сама' if kind == 'solo' else 'членом'}", "К" + card[4:], None, analog)
                rows, verd = rows + [r2], verd + v2
    r3, v3 = clean(e, S, x, xs)
    rows, verd = rows + r3, verd + v3
    meta = pd.DataFrame([{k: mm.get(k) for k in ("member", "seed", "year", "n_fit", "n_fit_pairs_dropped", "n_test", "n_trees", "max_tp_fit", "n_nonfinite", "wall_s", "n_jobs", "lightgbm",
                                                   "n_beta", "n_foreign_missing", "sup_mean_test")} | {"key12": mm["key"][:12], "code_sha12": mm["code_sha"][:12], "data_sha12": mm["data_sha"][:12]} for mm in metas])
    return {"e": e, "S": S, "rows": pd.DataFrame(rows), "verdict": pd.DataFrame(verd), "meta": meta, "accept": accept, "reads": pd.DataFrame(log).drop_duplicates(subset=["file"]).reset_index(drop=True)[["file"]]}


def nest(e, S: dict) -> dict:
    """Вложение: вес 0 даёт ENS.K побитно (пересчёт слоёв над gmix(f3, mon, ½) = ENS.K)."""
    D = e.D
    w0 = layered(e, E.ens3(D["f3"].to_numpy(), D["mon"].to_numpy(), D["mon"].to_numpy(), 0.0))
    return {"w0_vs_ensK_max_abs": float(np.abs(w0 - S["ENS.K"]).max()), "m17": E.own_m17(D, S["ENS.K"])}
