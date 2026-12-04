"""Таблицы листа: ступени (H22C_DEV), вердикт по условиям карточек (H22C_VERDICT), параметры PIT по годам, календарь и вложение."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22c import cal, ryady, sloi, verd as W
from models_v2.gl3v.lgbm_h22c.env import Env, gmix

NOTE_MON = "full MON просмотрен ранее (docs/otchety/gl3v/T4/K3/K3_CMP.md)"
H = cal.H


def stage_rows(e: Env, S: dict, fl: dict) -> list:  # xtask: длинная — линейный перечень строк таблицы
    """Строки ступеней листа. fl: ok / why по карточкам (вердикты уже посчитаны в run.build)."""
    D, R = e.D, []

    def add(rid, card, base, cand, seeds=True, kind="", ok=None, why="", note=""):
        r, m = W.row(D, S, rid, card, base, cand, seeds, note)
        r["вид"], r["итог"], r["причина"] = kind, ("принята" if ok else "нет") if ok is not None else "—", why
        R.append(r)
        return m
    add("CAP", "H22-8 потолок", "S3", "CAP", kind="ступень", ok=fl["cap"][0], why=fl["cap"][1])
    for c, t in (("c252", "режим со сдвигом 252 даты"), ("call", "потолок без условия режима")):
        add(f"CAP.{c}", "H22-8 контроль", "S3", f"CAP.{c}", False, "контроль", note=t)
    for k, m, lv in ryady.VARIANTS:
        add(f"CAP.v.{k}.{m}.{lv}", "H22-8 устойчивость", "S3", f"CAP.v.{k}.{m}.{lv}", False, "устойчивость", note=f"порог {k}, память {m}, уровень {lv}; после счёта не выбирается")
    add("CAL", "H22-9 календарь (γ = 0,5)", "S3", "CAL", kind="ступень (слагаемое)", ok=fl["cal"][0], why=fl["cal"][1], note="как самостоятельная ступень R2 ожидаемо не проходит (а)")
    add("CAL.perm", "H22-9 контроль", "S3", "CAL.perm", False, "контроль", note="категории переставлены зерном 0")
    add("CAL.pit", "H22-9 справочно", "S3", "CAL.pit", False, "устойчивость", note="γ PIT из 0; 0,5; 1")
    add("S4", "H22-10 S4", "S3", "S4", kind="ступень", ok=fl["s4"][0], why=fl["s4"][1], note="состав: " + ("потолок → календарь (γ PIT)" if fl["use_cal"] else "потолок (календарь не прошёл)"))
    if not fl["use_cal"]:
        add("S4L", "H22-10 буквально", "S3", "S4L", kind="устойчивость", note="потолок → календарь γ PIT, справочно")
    for c, t in (("S4g5", "γ = 0,5"), ("S4.c252", "контроль: режим 252"), ("S4.call", "контроль: без режима"), ("S4.perm", "контроль: категории переставлены"), ("S4.rev", "обратный порядок слоёв")):
        add(c, "H22-10 " + t, "S3", c, False, "контроль" if c.startswith("S4.") and c != "S4.rev" else "устойчивость")
    for name in ryady.ENS:
        ens_rows(e, S, fl, name, add)
    return R


def ens_rows(e: Env, S: dict, fl: dict, name: str, add) -> None:
    card = "H22-12" if name == "EQ" else "H22-11"
    ok, why = fl["ens"][name]
    mark = NOTE_MON if name.startswith("MON") else ""
    for stage, tag in ((f"{name}.S3", "→ срез → пол"), (f"{name}.ALL", "→ все слои")):
        for b in W.ens_bases(fl["s4_acc"]) if stage.endswith("ALL") else ("S3",):
            n20 = W.no20(e, S, stage, b)
            fin = (ok, why) if stage.endswith("ALL") and name != "MON25" else (None, "")
            add(f"{stage}@{b}", f"{card} {name} {tag}", b, stage, kind="ансамбль", ok=fin[0], why=fin[1], note=f"{mark}; без дат прогноза 2020-02…04 к {b}: {n20:+.2f} %".strip("; "))
    for stage in (f"{name}.c.S3", f"{name}.c.ALL"):
        for b in W.ens_bases(fl["s4_acc"]) if stage.endswith("ALL") else ("S3",):
            add(f"{stage}@{b}", f"{card} контроль уровня", b, stage, False, "контроль", note="F3 со сдвигом уровня ансамбля (по датам строго раньше d), те же слои")


def cond_rows(card: str, subj: str, base: str, m: dict) -> list:
    """Условия R2 (а)–(д) с числом и порогом."""
    c = V.conditions(m)
    spec = (("а", f"{m['gain_pct']:+.2f} %", "≥ 1,0 %"), ("б", f"{m['years_better']} лет из 5, худший {m['worst_year_pct']:+.2f} %", "≥ 3 лет и худший ≥ −5 %"),
            ("в", f"{m['tickers_better']} бумаг из 17", "≥ 10"), ("г", f"p {m['dm_nw_p1']:.3f}", "< 0,10"),
            ("д", " / ".join(f"{g:+.2f}" for g in m["seed_gains"]) if m["seed_gains"] else "—", "плюс на каждом из трёх зёрен"))
    return [{"карточка": card, "ступень": subj, "база": base, "условие": f"({k})", "значение": v, "порог": th, "выполнено": "да" if c[k] else "нет"} for k, v, th in spec]


def verdict_table(e: Env, S: dict, fl: dict, ens: dict) -> pd.DataFrame:  # xtask: длинная — линейный перечень условий
    D, R = e.D, []
    yes = lambda x: "да" if x else "нет"  # noqa: E731
    R += cond_rows("H22-8", "S3 → потолок", "S3", fl["cap_m"])
    for c in ("c252", "call"):
        g = V.metrics(D, S, "S3", f"CAP.{c}")["gain_pct"]
        R.append({"карточка": "H22-8", "ступень": f"контроль {c}", "база": "S3", "условие": "контроль < ½ эффекта", "значение": f"{g:+.2f} %", "порог": f"< {W.HALF * fl['cap_m']['gain_pct']:.2f} %", "выполнено": yes(g < W.HALF * fl["cap_m"]["gain_pct"])})
    R += cond_rows("H22-9 (самостоятельно)", "S3 → календарь γ 0,5", "S3", fl["cal_m"])
    R.append({"карточка": "H22-9", "ступень": "слагаемое", "база": "S3", "условие": "плюс на каждом зерне; ≥ 3 лет; худший ≥ −1 %; контроль < ½", "значение": fl["cal"][1], "порог": "—", "выполнено": yes(fl["cal"][0])})
    R += cond_rows("H22-10", "S4", "S3", fl["s4_m"])
    R.append({"карточка": "H22-10", "ступень": "S4", "база": "S3", "условие": "итог (R2 + контроли ступеней)", "значение": fl["s4"][1], "порог": "—", "выполнено": yes(fl["s4"][0])})
    for name, card in (("MON", "H22-11"), ("EQ", "H22-12")):
        v = ens[name]
        for b in v["bases"]:
            R += cond_rows(card, f"{name} под всеми слоями", b, v["m"][b])
            R.append({"карточка": card, "ступень": name, "база": b, "условие": "контроль уровня < ½ эффекта", "значение": f"{v['ctrl'][b]:+.2f} %", "порог": f"< {W.HALF * v['m'][b]['gain_pct']:.2f} %", "выполнено": yes(v["ctrl"][b] < W.HALF * v["m"][b]["gain_pct"])})
            for st, tag in ((f"{name}.S3", "→ срез → пол"), (f"{name}.ALL", "→ все слои")):
                top, sh = month_share(e, S, st, b)
                R.append({"карточка": card, "ступень": name, "база": b, "условие": f"справочно: месяц-лидер в выигрыше {tag} (месяц даты d)", "значение": f"{top}: {100 * sh:.1f} % выигрыша", "порог": "—", "выполнено": "справочно"})
            R.append({"карточка": card, "ступень": name, "база": b, "условие": "эффект сверх контроля уровня ≥ 1,0 п. п." if card == "H22-12" else "эффект без дат прогноза 2020-02…04 > 0",
                      "значение": f"{v['excess'][b]:+.2f} п. п." if card == "H22-12" else f"{v['no20'][b]:+.2f} %", "порог": "≥ 1,0" if card == "H22-12" else "> 0", "выполнено": yes(v["excess"][b] >= W.EXCESS_MIN if card == "H22-12" else v["no20"][b] > 0)})
        R.append({"карточка": card, "ступень": name, "база": "+".join(v["bases"]), "условие": "итог", "значение": fl["ens"][name][1], "порог": "—", "выполнено": yes(fl["ens"][name][0])})
    return pd.DataFrame(R)


def month_share(e: Env, S: dict, cand: str, base: str) -> tuple:
    """Месяц даты d с наибольшим вкладом в выигрыш М17 кандидата к базе и его доля в сумме вкладов."""
    from models_v2.gl3v.lgbm_h22c.env import _ql
    D = e.D
    w = 1.0 / (17 * D["ticker"].map(D.groupby("ticker").size())).to_numpy()
    mm = pd.Series((_ql(D["rv"], S[base]) - _ql(D["rv"], S[cand])) * w).groupby(D["date"].dt.to_period("M").astype(str).to_numpy()).sum()
    return str(mm.idxmax()), float(mm.max() / mm.sum())


def params_table(e: Env, par: dict) -> pd.DataFrame:
    """По годам: доля строк с потолком (β < ∞), режим затухания, средний β на строках с потолком, средняя доля γ календаря, доля строк с поправкой."""
    D, yr = e.D, e.D["yr"].to_numpy()
    from models_v2.gl3v.lgbm_h22c import market
    fade = e.rows_of(market.fade_mask(e.X), False).astype(bool)
    rows = []
    for y in sorted(set(yr)):
        m = yr == y
        b = np.asarray(par["CAP.beta"])[m]
        fin = np.isfinite(b)
        rows.append({"год": int(y), "доля_строк_в_режиме": float(fade[m].mean()), "доля_строк_с_потолком": float(fin.mean()), "β_среднее_при_потолке": float(b[fin].mean()) if fin.any() else float("nan"),
                     "γ_S4_среднее": float(np.asarray(par["S4L.gamma"])[m].mean()), "γ_календарь_PIT_среднее": float(np.asarray(par["CAL.gamma"])[m].mean()),
                     "доля_строк_с_ненулевым_коэф": float((e.coef[m] != 0).mean())})
    return pd.DataFrame(rows)


def calendar_table(e: Env) -> pd.DataFrame:
    """Категория даты цели: по календарю, видимому на d (PIT), против фактической (из панели; только для сравнения): число строк, строки без видимой категории."""
    D = e.D
    pit = np.asarray(e.tcat)[e.codes]
    exp_all = e.exp["date"]
    fact = cal.category(pd.DatetimeIndex(D["tp"]), exp_all)
    R = []
    for i, c in enumerate(cal.CATS):
        R.append({"категория": c, "строк_PIT": int((pit == i).sum()), "строк_факт": int((fact == i).sum()), "из_фактических_без_видимой_категории": int(((fact == i) & (pit < 0)).sum()),
                  "из_фактических_с_иной_категорией": int(((fact == i) & (pit >= 0) & (pit != i)).sum())})
    R.append({"категория": "неизвестна на d", "строк_PIT": int((pit < 0).sum()), "строк_факт": 0, "из_фактических_без_видимой_категории": int((pit < 0).sum()), "из_фактических_с_иной_категорией": 0})
    return pd.DataFrame(R)


def saturdays(e: Env) -> pd.DataFrame:
    """Рабочие субботы окна dev (дни торгов с dayofweek = 5): день d = на 22 сессии раньше, когда суббота становится целью; видна ли она на d (known_from ≤ d)."""
    days = e.days
    idx = days.index[days["date"].dt.dayofweek == 5]
    rows = []
    for i in idx:
        d = days["date"].iloc[i - H] if i >= H else pd.NaT
        rows.append({"суббота_t+": str(days["date"].iloc[i].date()), "день_d_за_22_сессии": str(d.date()) if pd.notna(d) else "—", "known_from": str(days["known_from"].iloc[i].date()),
                     "видна_на_d": "да" if pd.notna(d) and days["known_from"].iloc[i] <= d else "нет", "в_панели_dev": "да" if days["date"].iloc[i] in set(e.D["tp"]) else "нет"})
    return pd.DataFrame(rows, columns=["суббота_t+", "день_d_за_22_сессии", "known_from", "видна_на_d", "в_панели_dev"])


def nesting(e: Env, S: dict) -> dict:
    """Вложение (G3): max |Δ| — потолок без потолка (β = ∞), календарь γ = 0, S4 выключен, вес ансамбля 0 против S3; дрейф рыночной части и относительной части потолка."""
    D, f = e.D, S["S3"]
    on = e.rows_of(e.X["L504"]).astype(float)
    inf = np.full(len(f), np.inf)
    off = sloi.cap(f, e.codes, e.k, np.ones(len(f), bool), on, inf)
    r = {"cap_beta_inf": float(np.abs(off - f).max()), "cal_gamma0": float(np.abs(sloi.calendar(f, e.coef, 0.0) - f).max())}
    r["s4_off"] = float(np.abs(sloi.calendar(sloi.cap(f, e.codes, e.k, np.ones(len(f), bool), on, inf), e.coef, 0.0) - f).max())
    r["ens_w0"] = float(np.abs(e.s3(gmix(S["F3"], D["mon"].to_numpy(), 0.0)) - f).max())
    ln, ln0 = np.log(S["CAP"]), np.log(f)
    rel = lambda v: v - sloi.mean_by_date(e.codes, e.k, v)  # noqa: E731
    r["cap_relative_drift"] = float(np.abs(rel(ln) - rel(ln0)).max())
    r["cap_rows_changed"] = int((S["CAP"] != f).sum())
    r["early_rows"] = int((e.pr.n < sloi.MINP).sum())
    r["early_cap"] = float(np.abs(S["CAP"][e.pr.n < sloi.MINP] - f[e.pr.n < sloi.MINP]).max())
    return r
