"""Счёт листа В16-RVI22: база ENS.K (воспроизведение), ряды ступеней H22-50…52 под слоями ENS.K («сама» и «членом», вес ⅓), слой H22-53, контроли (только у ступеней, прошедших (а)–(е)),
условие (з) «мир с исключением» (только у принятых). Файлов не пишет (запись — `outputs`). Кадр, слои, строки условий — `lgbm_h22h.score` (импорт без правки).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c.env import _ql, gmix
from models_v2.gl3v.lgbm_h22h import score as H, store as HST
from models_v2.gl3v.lgbm_h22n import ens as E, panel
from models_v2.gl3v.lgbm_h22v import fits, layer, vneshnie as V

AE = ("а", "б", "в", "г", "д", "е")
KINDS = ("solo", "member")
NAME = {"solo": "сама", "member": "членом"}


def conds(row: dict) -> dict:
    """{условие: 'да' | 'нет' | 'н/п'} из строки «условия» таблицы."""
    return dict(re.findall(r"\((.)\)(да|нет|н/п)", str(row.get("условия", ""))))


def passes_ae(row: dict) -> bool:
    c = conds(row)
    return all(c.get(k) == "да" for k in AE)


def complete(name: str, root, inp: dict, out) -> bool:
    """Все 15 шагов ряда обучены с текущим ключом (без отказа)."""
    X, cols, bsha = fits.matrix(inp, name)
    dsha, code = fits.data_sha(root), fits.code_sha()
    return all(fits.HS.have(name, s, Y, fits.key_of(name, s, Y, dsha, bsha, cols, code), out) for s in SEEDS for Y in fits.YEARS)


def add_cand(e, S: dict, n_s: dict, name: str, root, inp: dict, out, metas: list) -> tuple:
    """Ряд name с диска → S[name.solo], S[name.member] (и зёрна). (x, xs)."""
    frames, ms = fits.load(name, root, inp, out)
    metas += ms
    xs = {s: E.align(e.D, frames[s]) for s in SEEDS}
    x = E.geo(list(xs.values()))
    if not np.isfinite(x).all() or not all(np.isfinite(v).all() for v in xs.values()):
        raise SystemExit(f"отказ: нечисловой прогноз у ряда {name} (разбор до причины, не фильтр)")
    for kind in KINDS:
        H.add(e, S, n_s, name, x, xs, kind)
    return x, xs


def judge(e, S: dict, key: str, ident: str, card: str, ctl, base: str = "ENS.K") -> tuple:
    return H.judge(e, S, key, ident, card, ctl, None, base)


def xbase(e, S: dict, root) -> tuple:
    """Мир с исключением: F3x, MONx (ряды листа H22H), ENS.Kx = F3x × MONx ½ под слоями (и по зёрнам)."""
    D, x, xs = e.D, {}, {}
    for nm in ("F3x", "MONx"):
        frames, _ = HST.load_member(nm, root)
        xs[nm] = {s: E.align(D, frames[s]) for s in SEEDS}
        x[nm] = E.geo(list(xs[nm].values()))
    S["ENS.Kx"] = H.layered(e, gmix(x["F3x"], x["MONx"], 0.5))
    for s in SEEDS:
        S[f"ENS.Kx.{s}"] = H.layered(e, gmix(xs["F3x"][s], xs["MONx"][s], 0.5))
    return x, xs


def lv(e, f: np.ndarray, p: np.ndarray) -> np.ndarray:
    D = e.D
    return layer.level_layer(D["date"].to_numpy(), D["tp"].to_numpy(), D["rv"].to_numpy(), f, p)[0]


def layer_rows(e, S: dict, inp: dict) -> tuple:
    """H22-53: слой над ENS.K и контроли (премия со сдвигом 252, с перестановкой лет) — всегда считаются. (строки, вердикты)."""
    D, G = e.D, inp["F"][["prem"]]
    prem = {"": G, "_s": V.shift_cyclic(G), "_p": V.permute_years(G)}
    for suf, g in prem.items():
        p = g["prem"].reindex(D["date"]).to_numpy(float)
        S[f"Lv{suf}"] = lv(e, S["ENS.K"], p)
        if suf == "":
            for s in SEEDS:
                S[f"Lv.{s}"] = lv(e, S[f"ENS.K.{s}"], p)
    rows, verd = [], []
    for key, ident, ctl in (("Lv", "H22-53 слой над ENS.K", ["Lv_s", "Lv_p"]), ("Lv_s", "контроль: премия со сдвигом 252", None), ("Lv_p", "контроль: премия, перестановка лет", None)):
        r, v = judge(e, S, key, ident, "H22-53" if ctl else "К53", ctl)
        rows, verd = rows + [r], verd + v
    return rows, verd


def xworld_rows(e, S: dict, x: dict, xs: dict, nm: str, xc: tuple, inp: dict, tag: str = "з") -> tuple:
    """(з): ступень nm с исключением против ENS.Kx в обеих строках. xc = (x, xs) ряда `<nm>_x`."""
    cx, cxs = xc
    S[f"{nm}_x.solo"] = H.layered(e, cx)
    S[f"{nm}_x.member"] = H.layered(e, E.ens3(x["F3x"], x["MONx"], cx, 1 / 3))
    for s in SEEDS:
        S[f"{nm}_x.solo.{s}"] = H.layered(e, cxs[s])
        S[f"{nm}_x.member.{s}"] = H.layered(e, E.ens3(xs["F3x"][s], xs["MONx"][s], cxs[s], 1 / 3))
    rows, verd = [], []
    for kind in KINDS:
        r, v = judge(e, S, f"{nm}_x.{kind}", f"{nm} с исключением {NAME[kind]} против ENS.Kx", f"{tag}-{fits.CARD[nm]}", None, "ENS.Kx")
        rows, verd = rows + [r], verd + v
    return rows, verd


def sprav(e, S: dict, n_s: dict, root, inp: dict, out, metas: list, passed: dict) -> tuple:
    """↺ Справка ПОСЛЕ просмотра таблицы (не критерий, в принятие не входит): контроли и мир с исключением у ступеней, не прошедших (а)–(е), если их ряды обучены."""
    rows, verd, xb = [], [], None
    for nm in fits.MAIN:
        cs, card = fits.CONTROLS[nm], fits.CARD[nm]
        if passed[nm] or not all(complete(c, root, inp, out) for c in cs):
            continue
        for c in cs:
            add_cand(e, S, n_s, c, root, inp, out, metas)
        for k in KINDS:
            r, v = judge(e, S, f"{nm}.{k}", f"справка: {nm} {NAME[k]} с контролями", f"справка-{card}", [f"{c}.{k}" for c in cs])
            r["итог"] = "справка: все (а)–(ж) да" if r["итог"] == "принята" else "справка: не принята"
            rows, verd = rows + [r], verd + v
            for c in cs:
                r2, v2 = judge(e, S, f"{c}.{k}", f"справка: контроль {c} {NAME[k]}", f"справка-К{card[4:]}", None)
                rows, verd = rows + [r2], verd + v2
        if complete(fits.XWORLD[nm], root, inp, out):
            xb = xb or xbase(e, S, root)
            frames, ms = fits.load(fits.XWORLD[nm], root, inp, out)
            metas += ms
            cxs = {s: E.align(e.D, frames[s]) for s in SEEDS}
            r, v = xworld_rows(e, S, xb[0], xb[1], nm, (E.geo(list(cxs.values())), cxs), inp, "справка-з")
            rows, verd = rows + r, verd + v
    return rows, verd


def where(e, S: dict, keys: list, base: str = "ENS.K") -> pd.DataFrame:
    """Описательно: где выигрыш (п. п. от М17 базы): в 1 % худших строк базы по QLIKE строки, в 2020-02…04 по дате цели, остальное. Сумма частей = эффект строки."""
    D = e.D
    lb = _ql(D["rv"], S[base])
    worst = lb >= np.quantile(lb, 0.99)
    w = 1.0 / (D.groupby("ticker")["rv"].transform("size").to_numpy() * D["ticker"].nunique())
    m_base = float((lb * w).sum())
    out_ = ~E.masks(D)["no2004"]
    rows = []
    for k in keys:
        d = (lb - _ql(D["rv"], S[k])) * w * 100.0 / m_base
        rows.append({"ряд": k, "эффект_%": float(d.sum()), "в_1%_худших_п.п.": float(d[worst].sum()), "в_остальных_п.п.": float(d[~worst].sum()), "в_2020-02…04_п.п.": float(d[out_].sum()),
                     "вне_2020-02…04_п.п.": float(d[~out_].sum()), "доля_потери_базы_в_1%_худших_%": float(100.0 * (lb * w)[worst].sum() / m_base), "строк_1%": int(worst.sum())})
    return pd.DataFrame(rows)


def build(root, out=fits.OUT, strict: bool = True) -> dict:
    """Таблицы листа по готовым рядам. strict=False — не падать на недостающих рядах контролей и мира с исключением, а вернуть список `need`."""
    log: list = []
    e, S, n_s = H.world(root, log)
    D, inp, need, metas, accept, passed = e.D, fits.inputs(root), [], [], {}, {}
    log += [{"file": panel.DISS_REL}, {"file": panel.PIT_REL}, {"file": "vneshnie: " + ", ".join(V.EXT_FILES)}]
    rows = [{"id": "ENS.K (воспроизведение)", "карточка": "база", "M17": E.own_m17(D, S["ENS.K"]), "итог": "база"}]
    verd = []
    for nm in fits.MAIN:
        card, cs = fits.CARD[nm], fits.CONTROLS[nm]
        add_cand(e, S, n_s, nm, root, inp, out, metas)
        trial = {k: judge(e, S, f"{nm}.{k}", f"{nm} {NAME[k]}", card, None) for k in KINDS}
        have_ctl = all(complete(c, root, inp, out) for c in cs)
        passed[nm] = any(passes_ae(trial[k][0]) for k in KINDS)
        if passed[nm] and not have_ctl:
            need += [c for c in cs if not complete(c, root, inp, out)]
            if strict:
                raise SystemExit(f"отказ: ступень {nm} прошла (а)–(е), нужны контроли {need} (--fit)")
        accept[card] = False
        for k in KINDS:
            if have_ctl and passes_ae(trial[k][0]):
                for c in cs:
                    if f"{c}.{k}" not in S:
                        add_cand(e, S, n_s, c, root, inp, out, metas)
                r, v = judge(e, S, f"{nm}.{k}", f"{nm} {NAME[k]}", card, [f"{c}.{k}" for c in cs])
                for c in cs:
                    r2, v2 = judge(e, S, f"{c}.{k}", f"контроль {c} {NAME[k]}", "К" + card[4:], None)
                    rows, verd = rows + [r2], verd + v2
            else:
                r, v = trial[k]
                r["итог"] = "не принята ((а)–(е) не выполнены; контроли не считались)" if not passes_ae(r) else "контроли не обучены"
            rows, verd = rows + [r], verd + v
            accept[card] = accept[card] or r["итог"] == "принята"
    r, v = layer_rows(e, S, inp)
    rows, verd = rows + r, verd + v
    accept["H22-53"] = any(x["итог"] == "принята" for x in r)
    xr, xv, need_x = x_world(e, S, root, inp, out, accept, metas, strict)
    rows, verd, need = rows + xr, verd + xv, need + need_x
    sr, sv = sprav(e, S, n_s, root, inp, out, metas, passed)
    rows, verd = rows + sr, verd + sv
    gde = where(e, S, [k for k in S if (k.endswith((".solo", ".member")) and k.count(".") == 1 and "_x" not in k) or k in ("Lv", "Lv_s", "Lv_p")])  # мир с исключением — не к ENS.K
    meta = pd.DataFrame([{k: mm.get(k) for k in ("member", "seed", "year", "n_fit", "n_test", "n_trees", "max_tp_fit", "n_nonfinite", "wall_s", "n_jobs", "lightgbm", "n_cols", "block_nan")}
                         | {"key12": mm["key"][:12], "code_sha12": mm["code_sha"][:12], "data_sha12": mm["data_sha"][:12]} for mm in metas])
    save = [k for k in S if (k.endswith((".solo", ".member")) and k.count(".") == 1) or k in ("ENS.Kx", "Lv", "Lv_s", "Lv_p", "Lv_x")]
    return {"e": e, "S": S, "rows": pd.DataFrame(rows), "verdict": pd.DataFrame(verd), "meta": meta, "gde": gde, "accept": accept, "need": need, "save": save,
            "reads": pd.DataFrame(log).drop_duplicates(subset=["file"]).reset_index(drop=True)[["file"]]}


def x_world(e, S: dict, root, inp: dict, out, accept: dict, metas: list, strict: bool) -> tuple:
    """(строки, вердикты, нужные ряды) условия (з) для принятых ступеней."""
    todo = [nm for nm in fits.MAIN if accept.get(fits.CARD[nm])]
    if not todo and not accept.get("H22-53"):
        return [], [], []
    x, xs = xbase(e, S, root)
    rows, verd, need = [], [], []
    for nm in todo:
        c = fits.XWORLD[nm]
        if not complete(c, root, inp, out):
            need.append(c)
            if strict:
                raise SystemExit(f"отказ: ступень {nm} принята, нужен ряд мира с исключением {c} (--fit)")
            continue
        frames, ms = fits.load(c, root, inp, out)
        metas += ms
        cxs = {s: E.align(e.D, frames[s]) for s in SEEDS}
        r, v = xworld_rows(e, S, x, xs, nm, (E.geo(list(cxs.values())), cxs), inp)
        rows, verd = rows + r, verd + v
    if accept.get("H22-53"):
        p = inp["F"]["prem"].reindex(e.D["date"]).to_numpy(float)
        S["Lv_x"] = lv(e, S["ENS.Kx"], p)
        for s in SEEDS:
            S[f"Lv_x.{s}"] = lv(e, S[f"ENS.Kx.{s}"], p)
        r, v = judge(e, S, "Lv_x", "H22-53 слой над ENS.Kx против ENS.Kx", "з-H22-53", None, "ENS.Kx")
        rows, verd = rows + [r], verd + v
    return rows, verd, need


def need(root, out=fits.OUT) -> list:
    return build(root, out, strict=False)["need"]
