"""W12-DX: таблицы и отчёт (план `docs/otchety/harj_struct/W12/DX/PLAN.md`, разд. 6). Ничего не пишет; числа отчёта — только из таблиц.
Статус: DEVELOPMENT / разведка на известной истории. Знак: Δ% = 100·(Q_new/Q_base − 1), минус — улучшение; вклад периода c_p = 100·Σ_p(l_new − l_base)/(n·Q_base), Σ c_p = Δ%.
API: `TABS`; `tables(L, res, models, bases) -> dict`; `check_sum(L, out, res) -> str` (D5); `check_sign(out) -> str` (D6); `render(out, status) -> str`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s13 import v6_0_q as Q
from models_v2.s16 import x1_w1_stat as SS

TABS = ("DX_TABLE", "DX_YEARS", "DX_MHAT", "DX_COEF", "DX_FEAT")
DAY, TOL = pd.Timestamp("2022-02-24"), 1e-10
NAMES = {"G1": "внутридневной порядок", "G2": "многодневная память", "G3": "надёжность измерения", "G4": "рыночный контекст", "ALL": "все группы",
         "I1": "b1 × c_rq", "I2": "b1 × a_close", "I3": "b1 × m_brd", "L0": "только уровень (справка)"}


def _losses(L, res, b, k, v):
    F = L["F"][b]
    return Q.ql(L["y"], F), Q.ql(L["y"], F * res[(b, k, v)]["m"])


def tables(L: dict, res: dict, models: dict, bases) -> dict:
    tp, n = pd.DatetimeIndex(L["tp"]), len(L["y"])
    day, pm = np.asarray(tp == DAY), SS.period_masks(tp)
    T, Y, M, Cf = [], [], [], []
    for b in bases:
        for k, (cols, prods) in models.items():
            vers = [v for v in ("real", "shift252") if (b, k, v) in res]
            com = np.logical_and.reduce([res[(b, k, v)]["act"] for v in vers]) if len(vers) == 2 else None
            for v in vers:
                r, (lb, ln) = res[(b, k, v)], _losses(L, res, b, k, v)
                qb, qn, key = float(lb.mean()), float(ln.mean()), dict(base=b, model=k, version=v)
                T.append(dict(key, n=n, n_active=int(r["act"].sum()), q_base=qb, q_new=qn, dq=qn - qb, delta_pct=100.0 * (qn / qb - 1.0),
                              c_day_pp=100.0 * float((ln - lb)[day].sum()) / (n * qb), delta_wo_day_pct=100.0 * (float(ln[~day].mean()) / float(lb[~day].mean()) - 1.0),
                              n_common=int(com.sum()) if com is not None else np.nan, c_common_pp=100.0 * float((ln - lb)[com].sum()) / (n * qb) if com is not None else np.nan))
                c = SS.contrib(ln, lb, pm)
                Y += [dict(key, period=p, n=int(mk.sum()), n_active=int((r["act"] & mk).sum()), contrib_pp=c[p], delta_pct=100.0 * (float(ln[mk].mean()) / float(lb[mk].mean()) - 1.0))
                      for p, mk in pm.items()]
                lm, h = np.log(r["m"][r["act"]]), r["h"][r["act"]]
                M.append(dict(key, n_active=len(lm), sd_lnm=float(lm.std(ddof=1)) if len(lm) > 1 else np.nan, share_abs_gt_01=float((np.abs(lm) > 0.1).mean()) if len(lm) else np.nan,
                              share_clip=float((np.abs(h) > 0.5).mean()) if len(h) and np.isfinite(h).all() else np.nan,
                              min_lnm=float(lm.min()) if len(lm) else np.nan, max_lnm=float(lm.max()) if len(lm) else np.nan))
                if v == "real" and cols and r["last"]:
                    terms = list(cols) + ["%s×%s" % (cols[i], cols[j]) for i, j in prods]
                    Cf += [dict(base=b, model=k, refit=str(r["last"][0].date()), n_pool=r["last"][1], term=t, beta=float(x)) for t, x in zip(terms, r["last"][2])]
    return {"DX_TABLE": pd.DataFrame(T), "DX_YEARS": pd.DataFrame(Y), "DX_MHAT": pd.DataFrame(M), "DX_COEF": pd.DataFrame(Cf)}


def check_sum(L: dict, out: dict, res: dict) -> str:
    """D5: Σ c_p = Δ% во всех строках; мутант «выброшенная дата» (24.02.2022 вне периода 2022) ломает тождество."""
    t, y = out["DX_TABLE"].set_index(["base", "model", "version"]), out["DX_YEARS"]
    gap = (y.groupby(["base", "model", "version"])["contrib_pp"].sum() - t["delta_pct"]).abs().max()
    if not gap <= TOL:
        raise SystemExit("D5: Σ вкладов периодов ≠ Δ%% (%.3g)" % gap)
    tp = pd.DatetimeIndex(L["tp"])
    pm = SS.period_masks(tp)
    cut = dict(pm, **{"2022": pm["2022"] & ~np.asarray(tp == DAY)})
    lb, ln = _losses(L, res, "W9-U1n", "ALL", "real")
    bad = abs(sum(SS.contrib(ln, lb, cut).values()) - 100.0 * (float(ln.mean()) / float(lb.mean()) - 1.0))
    if not bad > TOL:
        raise SystemExit("D5: мутант «выброшенная дата» не пойман (%.3g)" % bad)
    return "D5 ok: Σ вкладов периодов = Δ%% во всех %d строках (max |Δ| %.2g ≤ 1e-10); мутант «выброшенная дата» пойман (%.3g)" % (len(t), gap, bad)


def check_sign(out: dict) -> str:
    t = out["DX_TABLE"]
    sgn = lambda df: bool((np.sign(df["delta_pct"]) == np.sign(df["q_new"] - df["q_base"])).all())  # noqa: E731
    if not (sgn(t) and not sgn(t.assign(delta_pct=-t["delta_pct"]))):
        raise SystemExit("D6: знак Δ не согласован или мутант знака не пойман")
    return "D6 ok: знак Δ% = знак Q_new − Q_base во всех строках; мутант перевёрнутого знака пойман"


def f3(x) -> str:
    return "—" if not np.isfinite(x) else "%+.3f" % x


def render(out: dict, status: str) -> str:
    t, y, mh = out["DX_TABLE"], out["DX_YEARS"], out["DX_MHAT"]
    g = {(r.base, r.model, r.version): r for r in t.itertuples()}
    bases, models = list(dict.fromkeys(t["base"])), list(dict.fromkeys(t["model"]))
    L = ["# W12-DX — остаточная прогнозная информация сильных баз (Ж-291 разд. 5)", "",
         "Статус: **%s**; не регистрация, не кандидат, не независимое подтверждение. План — `PLAN.md` (записан до счёта). Числа — из `DX_*.csv` этим генератором." % status,
         "Объект: e = Y/F − 1; модель — гребень ln m по PIT-признакам группы, помесячно по закрытым парам; m̂ нормирован к среднему 1 на прошлом пуле (условная форма), L0 — только уровень.",
         "Знак: Δ% = 100·(Q(F·m̂)/Q(F) − 1), минус — улучшение. Контроль — те же модели на признаках сессии s − 252. Справка E[m − 1 − log m] — только как тождество, без подстановки m̂.", "",
         "## 1. Δ%% QLIKE на всех %d датах" % int(t["n"].iloc[0]), "",
         "| модель | база | Δ%% | Δ%% контроль 252 | вклад 24.02.2022, п.п. | Δ%% без 24.02.2022 | общие даты: реальная / контроль, п.п. | активных дат: реальная / контроль |".replace("%%", "%"),
         "|---|---|---|---|---|---|---|---|"]
    for k in models:
        for b in bases:
            r, s = g[(b, k, "real")], g.get((b, k, "shift252"))
            L.append("| %s (%s) | %s | %s | %s | %s | %s | %s / %s | %d / %s |" % (k, NAMES[k], b, f3(r.delta_pct), f3(s.delta_pct) if s else "—", f3(r.c_day_pp), f3(r.delta_wo_day_pct),
                                                                         f3(r.c_common_pp), f3(s.c_common_pp) if s else "—", r.n_active, str(s.n_active) if s else "—"))
    per = list(dict.fromkeys(y["period"]))
    L += ["", "## 2. Вклад периодов в Δ%, п.п. (реальная версия; база W9-U1n; остальные базы и контроль — `DX_YEARS.csv`)", "", "| модель | " + " | ".join(per) + " |", "|---" * (len(per) + 1) + "|"]
    yy = y[(y["version"] == "real") & (y["base"] == "W9-U1n")].set_index(["model", "period"])["contrib_pp"]
    L += ["| %s | %s |" % (k, " | ".join(f3(yy[(k, p)]) for p in per)) for k in models]
    L += ["", "## 3. Множитель на активных датах (реальная версия)", "", "| модель | база | сд ln m̂ | доля |ln m̂| > 0,1 | доля обрезки h | min ln m̂ | max ln m̂ |", "|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %.4f | %.3f | %s | %s | %s |" % (r.model, r.base, r.sd_lnm, r.share_abs_gt_01, "—" if not np.isfinite(r.share_clip) else "%.3f" % r.share_clip, f3(r.min_lnm), f3(r.max_lnm))
          for r in mh[mh["version"] == "real"].itertuples()]
    L += ["", "## 4. Формулировки по таблице (правило генератора: «ниже» = Δ% < 0; «ниже контроля» = вклад на общих датах реальной версии < контрольной)", ""]
    for b in bases:
        good = [k for k in models if g[(b, k, "real")].delta_pct < 0 and (b, k, "shift252") in g and g[(b, k, "real")].c_common_pp < g[(b, k, "shift252")].c_common_pp]
        flip = [k for k in models if np.sign(g[(b, k, "real")].delta_pct) != np.sign(g[(b, k, "real")].delta_wo_day_pct)]
        L.append("- %s: численно ниже базы и ниже контроля разрушения — %s; знак Δ меняется без 24.02.2022 — %s." % (b, ", ".join(good) or "нет", ", ".join(flip) or "нет"))
    cf = out["DX_COEF"]
    L += ["", "## 5. β последнего месяца (стандартизованные признаки, отклик ln(Y/F); база W9-U1n; все базы — `DX_COEF.csv`)", ""]
    for k, s in cf[cf["base"] == "W9-U1n"].groupby("model", sort=False):
        L.append("- %s (переоценка %s, пул %d): %s" % (k, s["refit"].iloc[0], int(s["n_pool"].iloc[0]), "; ".join("%s %s" % (r.term, f3(r.beta)) for r in s.itertuples())))
    L += ["", "## 6. Оговорки", "",
          "- Разведка на изученной истории (все даты панели видели прежние этапы); p-значений и интервалов нет — число прогонов на одной панели %d, их смысл не определён." % len(t),
          "- Нормировка m̂ к среднему 1 на пуле убирает уровень: групповые модели измеряют условную форму; уровень — отдельная строка L0.",
          "- Линейный гребень по ≤ 5 признакам не представляет нелинейных и последовательных эффектов (агрегация A, память B, фильтр C): отрицательный результат их не закрывает (Ж-291 разд. 5).",
          "- G2 считается от F своей базы; G1, G3, G4 общие для баз. Контроль G2 — с F пары сдвинутой сессии.", ""]
    return "\n".join(L)
