"""Лист С: сборка всех таблиц (csv) из рядов. Ничего не пишет (запись — `spec_run --write`). Окна и определения — `spec_calc`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common.data import ROOT
from . import spec_calc as C, spec_orig as O, spec_series as SS, spec_tables2 as T2

DOC_T = ROOT / "docs/plany/Целевые_значения_глава3.md"
HS = SS.HS
SPEC_NAME = {"orig": "исходная (печатный ряд)", "cur": "текущая", "cur_i5": "текущая h5, действующая в R14"}
BASE_NAME = {"exact": "точная HAR-J R14", "simple": "простая HAR-J R14", "print": "печатный HAR-J диссертации"}
NAN = float("nan")


def targets(heading: str) -> dict:
    """Цели XGBoost h1/h5/h22 из `Целевые_значения_глава3.md`: первая строка `| XGBoost |` после заголовка с префиксом `heading`."""
    ls, on = DOC_T.read_text(encoding="utf-8").splitlines(), False
    for s in ls:
        on = on or s.startswith(heading)
        if on and s.startswith("| XGBoost |"):
            v = [float(x.strip().replace(",", ".")) for x in s.strip("|").split("|")[1:4]]
            return dict(zip(HS, v))
    raise ValueError(f"нет цели XGBoost после «{heading}»")


def targets_vs_harj() -> tuple:
    """Цели «бустинг против HAR-J» (XGBoost h1/h5/h22, %; минус — бустинг лучше) из первой строки `| XGBoost |` после «**Бустинги против HAR-J» в `Целевые_значения_глава3.md`
    и источник «путь:строка». Число читается из документа, в код не вписано."""
    on = False
    for i, s in enumerate(DOC_T.read_text(encoding="utf-8").splitlines(), 1):
        on = on or s.startswith("**Бустинги против HAR-J")
        if on and s.startswith("| XGBoost |"):
            v = [float(x.strip().replace("−", "-").replace("%", "").replace(",", ".")) for x in s.strip("|").split("|")[1:4]]
            return dict(zip(HS, v)), f"{O.REL(DOC_T)}:{i}"
    raise ValueError("нет строки XGBoost после «Бустинги против HAR-J»")


BASES = ("exact", "simple", "print")
BASE_COLS = ("id", "status", "n_rows", "m17_x", "m17_base", "rel_pct", "p_one", "p_two")


def protiv_harj(dm: pd.DataFrame, tgt: dict, tsrc: str) -> pd.DataFrame:
    """Сводка «против какой HAR-J»: на каждый (исходная | текущая, h) окно full и три базы (точная R14, простая/рекомендованная R14, печатная) рядом — из таблицы DM (S3_DM);
    цель «бустинг против HAR-J» — константа документа. Строки и числа копируются, ничего не пересчитывается."""
    rows = []
    for k in ("orig", "cur"):
        for h in HS:
            sub = dm[(dm["spec"] == k) & (dm["h"] == h) & (dm["window"] == "full")]
            r = {"spec": k, "spec_id": sub["spec_id"].iloc[0], "h": h}
            for b in BASES:
                x = sub[sub["base"] == b]
                if len(x) != 1:
                    raise ValueError(f"{k} h{h} {b}: строк в S3_DM {len(x)}, нужна одна")
                x = x.iloc[0]
                r |= {f"{b}_id": x["base_id"], f"{b}_status": x["status"], f"{b}_n_rows": x["n_rows"], f"{b}_m17_x": x["m17_x"], f"{b}_m17_base": x["m17_base"],
                      f"{b}_rel_pct": x["rel_pct"], f"{b}_p_one": x["p_one"], f"{b}_p_two": x["p_two"]}
            rows.append(r | {"target_pct": tgt[h], "target_source": tsrc})
    return pd.DataFrame(rows)


def _har(h: int) -> dict:
    """Базы HAR-J горизонта: ключ -> (id, КЛ, кадры | None, причина)."""
    out = {}
    for role in ("exact", "simple"):
        v = SS.har_version(h, role)
        if v is None:
            same = " (точная = рекомендованная)" if role == "simple" else ""
            out[role] = (f"нет роли {role}", "", None, f"в FIX_h{h}.json у HAR-J роли {role} нет{same}", NAN)
            continue
        try:
            out[role] = (v["series_id"], v["kl"], SS.har_frames(v), "", NAN)
        except SS.NoSeries as e:
            out[role] = (v["series_id"], v["kl"], None, "нет ряда: " + str(e).replace(f"{ROOT}/", ""), float(v["numbers"]["m17_full"]))
    out["print"] = ("har_h%d_annual.parquet" % h, "—", SS.printed("har", h), "", NAN)
    return out


def load_all() -> dict:
    """Все ряды: кадры спецификаций, базы HAR-J, потери собственных строк с t⁺."""
    fr = {h: SS.printed("xgboost", h) for h in HS}
    spec = {("orig", h): fr[h] for h in HS} | {("cur", h): SS.current(h) for h in HS} | {("cur_i5", 5): SS.current_i5()}
    own = {k: C.attach_tp(C.own_L(f), SS.tp_of(k[1]), k[1]) for k, f in spec.items()}
    ids = {("orig", h): f"xgboost_h{h}_annual.parquet" for h in HS} | {("cur", h): SS.SPECS[h][0] for h in HS} | {("cur_i5", 5): SS.I5[0]}
    return {"print": fr, "t19": {h: SS.printed_test2019(h) for h in HS}, "spec": spec, "own": own, "ids": ids, "har": {h: _har(h) for h in HS}}


def t_year(D: dict) -> pd.DataFrame:
    rows = []
    for (k, h), L in D["own"].items():
        for r in C.year_table(L).to_dict("records"):
            rows.append({"spec": k, "spec_id": D["ids"][(k, h)], "h": h} | r)
    return pd.DataFrame(rows)


def t_itog(D: dict, tfull: dict) -> pd.DataFrame:
    rows = []
    for (k, h), L in D["own"].items():
        a, s = C.totals(L), C.totals(C.strict(L))
        rows.append({"spec": k, "spec_id": D["ids"][(k, h)], "h": h, "n_rows": a["n_rows"], "D1": a["D1"], "M17": a["M17"], "n_rows_strict": s["n_rows"], "D1_strict": s["D1"],
                     "M17_strict": s["M17"], "target_full": tfull[h], "dev_M17_pct": C.dev_pct(a["M17"], tfull[h]), "dev_D1_pct": C.dev_pct(a["D1"], tfull[h]),
                     "dev_M17_strict_pct": C.dev_pct(s["M17"], tfull[h])})
    return pd.DataFrame(rows)


def t_2019(D: dict, tfull: dict, t19: dict) -> pd.DataFrame:
    rows = []
    items = [(k, h, D["ids"][(k, h)], L, "walk-forward, год 2019") for (k, h), L in D["own"].items()]
    items += [("print_t19", h, f"test_2019/xgboost_h{h}.parquet", C.own_L(D["t19"][h]), "печатный «тест 2019» (обучение один раз)") for h in HS]
    for k, h, sid, L, note in items:
        a = C.totals(L, (2019,))
        pool = float(L[L["year"] == 2019]["a"].mean())
        rows.append({"spec": k, "spec_id": sid, "h": h, "note": note, "n_rows_2019": a["n_rows"], "pool_2019": pool, "M17_2019": a["M17"], "target_test2019": t19[h],
                     "dev_pool_pct": C.dev_pct(pool, t19[h]), "dev_M17_pct": C.dev_pct(a["M17"], t19[h])})
    return pd.DataFrame(rows)


def t_bumagi(D: dict) -> pd.DataFrame:
    rows = []
    for h in HS:
        o, c = C.ticker_table(D["own"][("orig", h)]), C.ticker_table(D["own"][("cur", h)])
        i5 = C.ticker_table(D["own"][("cur_i5", 5)]) if h == 5 else None
        for t in o.index:
            r = {"h": h, "ticker": t, "n_orig": int(o.loc[t, "n_rows"]), "n_cur": int(c.loc[t, "n_rows"]), "q_orig": float(o.loc[t, "q"]), "q_cur": float(c.loc[t, "q"]),
                 "delta_pct": C.rel_pct(float(c.loc[t, "q"]), float(o.loc[t, "q"])), "q_cur_i5": float(i5.loc[t, "q"]) if i5 is not None else NAN}
            rows.append(r)
    return pd.DataFrame(rows)


def t_dm(D: dict) -> pd.DataFrame:
    rows, main = [], {}
    for (k, h), fa in D["spec"].items():
        for bk in ("exact", "simple", "print"):
            bid, kl, fb, why, m_man = D["har"][h][bk]
            L = C.pair_L(fa, fb) if fb is not None else None
            for w, yrs in C.WINDOWS.items():
                r = {"spec": k, "spec_id": D["ids"][(k, h)], "h": h, "base": bk, "base_id": bid, "base_kl": kl, "window": w, "status": "ок" if L is not None else why,
                     "main": "да" if (k in ("orig", "cur") and bk == "exact" and w == "full") else "нет", "note": "один год, мало наблюдений" if w == "2019" else ""}
                if L is None:
                    r |= {c: NAN for c in ("n_rows", "T", "lag", "m17_x", "m17_base", "rel_pct", "dm", "dm_hln", "p_one", "p_rev", "p_two")}
                    if np.isfinite(m_man) and w == "full":  # ряда нет: М17 базы — число манифеста (на собственных строках), DM не считается
                        mx = C.totals(D["own"][(k, h)], yrs)["M17"]
                        r |= {"m17_x": mx, "m17_base": m_man, "rel_pct": C.rel_pct(mx, m_man), "status": why + "; М17 базы — число манифеста FIX, не на общих строках, DM не считается"}
                else:
                    r |= C.dm_row(L, h, yrs)
                r["p_holm"] = NAN
                rows.append(r)
                if r["main"] == "да":
                    main[(k, h)] = len(rows) - 1
    order = [(k, h) for k in ("orig", "cur") for h in HS]
    hp = C.holm_main([rows[main[o]]["p_one"] if o in main and np.isfinite(rows[main[o]]["p_one"]) else None for o in order])
    for o, p in zip(order, hp):
        if o in main and p is not None:
            rows[main[o]]["p_holm"] = p
    return pd.DataFrame(rows)


def t_para(D: dict) -> pd.DataFrame:
    """Исходная против текущей: общие строки (с DM) и собственные строки каждого ряда; a — текущая, b — исходная."""
    rows = []
    for (k, h), fa in D["spec"].items():
        if k == "orig":
            continue
        L = C.pair_L(fa, D["spec"][("orig", h)])
        own_a, own_b = D["own"][(k, h)], D["own"][("orig", h)]
        for w, yrs in C.WINDOWS.items():
            ta, tb = C.totals(L, yrs, "a"), C.totals(L, yrs, "b")
            d = C.dm_row(L, h, yrs)
            rows.append({"h": h, "cur_spec": k, "cur_id": D["ids"][(k, h)], "scope": "общие строки", "window": w, "n_rows_orig": int(own_b["year"].isin(yrs).sum()), "n_rows_cur": int(own_a["year"].isin(yrs).sum()),
                         "n_rows": ta["n_rows"], "m17_orig": tb["M17"], "m17_cur": ta["M17"], "d1_orig": tb["D1"], "d1_cur": ta["D1"], "rel_pct": d["rel_pct"], "dm_hln": d["dm_hln"],
                         "p_one": d["p_one"], "p_rev": d["p_rev"], "p_two": d["p_two"]})
            oa, ob = C.totals(own_a, yrs), C.totals(own_b, yrs)
            rows.append({"h": h, "cur_spec": k, "cur_id": D["ids"][(k, h)], "scope": "собственные строки", "window": w, "n_rows_orig": ob["n_rows"], "n_rows_cur": oa["n_rows"],
                         "n_rows": min(ob["n_rows"], oa["n_rows"]), "m17_orig": ob["M17"], "m17_cur": oa["M17"], "d1_orig": ob["D1"], "d1_cur": oa["D1"], "rel_pct": C.rel_pct(oa["M17"], ob["M17"]),
                         "dm_hln": NAN, "p_one": NAN, "p_rev": NAN, "p_two": NAN})
    return pd.DataFrame(rows)


def t_y(D: dict) -> pd.DataFrame:
    rows = []
    for h in HS:
        pr = D["print"][h]
        others = [("cur", D["ids"][("cur", h)], D["spec"][("cur", h)])] + ([("cur_i5", SS.I5[0], D["spec"][("cur_i5", 5)])] if h == 5 else [])
        others += [(f"har_{bk}", D["har"][h][bk][0], D["har"][h][bk][2]) for bk in ("exact", "simple", "print") if D["har"][h][bk][2] is not None]
        for name, sid, fb in others:
            rows.append({"h": h, "compare": f"печатный XGBoost против {name}", "other_id": sid} | C.y_check(pr, C.core.clip_frames(fb)))
    return pd.DataFrame(rows)


def build_all() -> dict:
    D = load_all()
    tfull, t19 = targets("### 2.1"), targets("### 3.3")
    yr = t_year(D)
    yt = {h: yr[(yr["spec"] == "orig") & (yr["h"] == h)].reset_index(drop=True) for h in HS}
    dm = t_dm(D)
    tgt, tsrc = targets_vs_harj()
    base = {"S0_Y": t_y(D), "S1_GIPERPARAMETRY": O.hyper_cells(), "S1_PROISHOZHDENIE": O.origin_checks(D["print"], yt), "S1_RYAD": O.printed_info(D["print"]),
            "S1_D1_PECHAT": O.d1_vs_print(D["print"], D["t19"]), "S2_GODY": yr, "S2_ITOG": t_itog(D, tfull), "S2_2019": t_2019(D, tfull, t19), "S2_BUMAGI": t_bumagi(D),
            "S3_DM": dm, "S4_PARA": T2.holm_for_para(t_para(D)), "S5_PROTIV_HARJ": protiv_harj(dm, tgt, tsrc)}
    return base | T2.build_extra(D, tgt, tsrc)  # дополнение 04.12 (круг 2): новые таблицы после существующих
