"""REB: контекст расчёта — все пересобранные величины в одном месте (собственная реализация)."""
import numpy as np
import pandas as pd

import reb_core as C
import reb_dm as D
import reb_lib as L
import reb_old as O
import reb_t19 as T

SEVEN = L.MODELS
FOUR = ["HAR-J", "XGBoost", "LightGBM", "Гибрид"]
T19_MODELS = ["HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"]


def unit_ids():
    """Соответствие (модель, h) -> (id исправленной, id итоговой) тестa 2019: по T2019.csv (метки exact/rec/both/m7/hyb/res)."""
    ref = pd.read_csv(L.GL + "TAB/T2019/T2019.csv")
    out = {}
    for m in T19_MODELS:
        for h in L.HS:
            r = ref[(ref["model"] == m) & (ref["h"] == h)]
            tag = dict(zip(r["tag"], r["id"]))
            if m == "Гибрид":
                uid = tag.get("hyb") or tag.get("res")
                out[(m, h)] = (uid, uid)
            elif m in ("GJR-GARCH", "LSTM", "GRU"):
                out[(m, h)] = (tag["m7"], tag["m7"])
            else:
                ex = tag.get("exact") or tag.get("both")
                rc = tag.get("rec") or tag.get("both")
                out[(m, h)] = (ex, rc)
    return out


def exact_version(h, model):
    for v in L.snapshot()["fix"][str(h)]["versions"]:
        if v["model"] == model and v["role"] == "exact":
            return v
    return None


class Ctx:
    pass


def compute():
    x = Ctx()
    snap = L.snapshot()
    x.snap = snap
    x.fr = C.loss_frames()                       # собственные ключи, рекомендованные версии
    x.cf = C.common_frames(x.fr)                 # общие ключи семи рядов
    x.m17_own = {k: L.m17(v[0]) for k, v in x.fr.items()}
    x.m17_com = {k: L.m17(v) for k, v in x.cf.items()}
    x.d1_own = {k: L.d1(v[0]) for k, v in x.fr.items()}
    x.d1_com = {k: L.d1(v) for k, v in x.cf.items()}
    x.n_com = {k: len(v) for k, v in x.cf.items()}
    x.rm = {k: L.rmse_mae(v) for k, v in x.cf.items()}
    # точные версии (для 3.6 «исправленный», DM)
    x.ex = {}
    x.ex_m17 = {}
    for h in L.HS:
        for m in ["HAR-J", "XGBoost", "LightGBM"]:
            v = exact_version(h, m)
            lf = L.loss_frame(L.load_version(h, v))
            x.ex[(m, h)] = (lf, v["series_id"], v["kl"])
            x.ex_m17[(m, h)] = L.m17(lf)
    # годовые M17: свои и общие ключи, 4 модели
    x.yr_own = {}
    x.yr_com = {}
    for h in L.HS:
        for m in FOUR:
            for nm, src, dst in (("own", x.fr[(m, h)][0], x.yr_own), ("com", x.cf[(m, h)], x.yr_com)):
                for y, g in src.groupby(src["date"].dt.year):
                    try:
                        dst[(m, h, int(y))] = (L.m17(g), len(g))
                    except ValueError:
                        dst[(m, h, int(y))] = (None, len(g))
    # старые ряды
    x.old_d1 = {k: O.d1_old(*k) for k in O.WF_FILE}
    x.old_t19 = {(m, h): O.t19_old(m, h) for m in T19_MODELS for h in L.HS}
    x.old_year = {}
    x.old_year_m17 = {}
    for h in L.HS:
        for m in FOUR:
            o = O.wf_frame(m, h)
            o = o[(o.y > 0) & (o.f > 0)]
            o = o.assign(loss=L.qlike_loss(o.y, o.f))
            for y, g in o.groupby(o["date"].dt.year):
                if y <= 2025 or m == "HAR-J":
                    x.old_year[(m, h, int(y))] = (float(g["loss"].mean()), len(g))
                    x.old_year_m17[(m, h, int(y))] = float(g.groupby("ticker")["loss"].mean().mean())
    x.t_simple = {h: O.simple_t_pool(h) for h in L.HS}
    # тест 2019
    uid = unit_ids()
    x.uid = uid
    U = T.units()
    x.t19_a = {}
    x.t19_b = {}
    x.t19_rec12 = {}
    cache = {}
    for (m, h), (ue, ur) in uid.items():
        for u in {ue, ur}:
            if (u, h) in cache:
                continue
            a = T.m17_2019(T.route_a(u, h))
            b = None
            if (u, h) in U and U[(u, h)]["src"] == "fix":
                try:
                    b = T.m17_2019(T.route_b(U[(u, h)]))
                except Exception as e:      # схема не поддержана независимым маршрутом
                    b = ("ERR", repr(e)[:80])
            elif m in ("GJR-GARCH", "LSTM", "GRU"):
                b = T.m7_2019(m, h)
            cache[(u, h)] = (a, b)
        x.t19_a[(m, h)] = (cache[(ue, h)][0], cache[(ur, h)][0])
        x.t19_b[(m, h)] = (cache[(ue, h)][1], cache[(ur, h)][1])
    for (m, h), v in x.fr.items():
        lf = v[0]
        s = lf[lf["date"].dt.year == 2019]
        x.t19_rec12[(m, h)] = (L.m17(s), len(s))
    # DM
    x.dm = {}
    for h in L.HS:
        hyb = x.fr[("Гибрид", h)][0]
        for m in ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "GRU", "LSTM"]:
            base = x.ex[(m, h)][0] if m in ("HAR-J", "XGBoost", "LightGBM") else x.fr[(m, h)][0]
            s, n = D.dseries(hyb, base)
            r = D.dm_hln(s.to_numpy(), h)
            r["n"] = n
            r["D"] = s.to_numpy()
            x.dm[(m, h)] = r
    for fam in (["HAR-J", "XGBoost", "LightGBM"], ["GJR-GARCH", "LSTM", "GRU"]):
        ps = {(m, h): x.dm[(m, h)]["p1"] for m in fam for h in L.HS}
        hp = D.holm(ps, 9)
        for k, v in hp.items():
            x.dm[k]["p_holm"] = v
    for k, r in x.dm.items():
        r["p_boot"] = D.boot_p(r["D"], k[1])
        r["status"] = D.status(r["p_holm"], r["p_boot"])
    return x
