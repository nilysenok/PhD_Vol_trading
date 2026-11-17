"""W9-DX: таблицы 3 (систематическая ошибка формы) и 5 (состояния, известные до выпуска) и `REPORT.md` — только из таблиц (числа в тексте берутся из тех же DataFrame, что пишутся в CSV).
Статус: DEVELOPMENT / разведка, после аудита W9; срезы найдены после просмотра ошибок и не являются правилом переключения (Ж-289 п. 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18.w9dx_tab import BASES, NOTE, TOL, U, U1, nw_se, pit_group, retro_group

STB = (U1, "S-RCK", "K2", "K3")
STN = ("(а) ln F_A относительно своего прошлого, PIT-терцили", "(б) |δ_M| месяца (известен в начале месяца), PIT-терцили по месяцам", "(в) доля обрезки h в прошлом месяце: 0 / > 0",
       "(г) ln среднего RV последних 20 дат (t⁺ ≤ d), PIT-терцили")
GC = ("н/д (нет прошлого месяца с активными строками)", "1 (доля обрезки = 0)", "2 (доля > 0)")
GL = ("н/д (нет значения или истории)", "1 (нижний терциль)", "2 (средний)", "3 (верхний)")


def shape_table(L: dict) -> pd.DataFrame:
    """r_t = ln(RV_t / F_U1n,t) по децилям h (h = ln F_U1n − ln F_A + m_T, т. е. h после обрезки; до обрезки — в `DX_CLIP`) и терцилям z̃_j; пороги PIT (≤ d) и ретроспективно (вся выборка)."""
    act, ls = L["act"], L["ls"]
    r, lag, rows = np.where(act, np.log(L["rv"] / L["F"][U]), np.nan), S.nw_lag(int(act.sum())), []
    for nm, x, k in [("h", L["hc"], 10)] + [("z̃%d" % (j + 1), L["z"][:, j], 3) for j in range(3)]:
        for mode, g in (("PIT (≤ d)", pit_group(x, k)), ("ретроспективно, разведка", retro_group(x, k))):
            for i in range(0 if mode.startswith("PIT") else 1, k + 1):
                s = (g == i) & act
                rows.append(dict(variable=nm, mode=mode, group=i, n=int(s.sum()), mean_x=float(np.mean(x[s])) if s.any() else np.nan, mean_r=float(r[s].mean()) if s.any() else np.nan,
                                 se_nw=nw_se(r, s, lag), qlike_u1n=float(ls[U][s].mean()) if s.any() else np.nan, qlike_u1=float(ls[U1][s].mean()) if s.any() else np.nan))
    t = pd.DataFrame(rows)
    t["t_stat"] = t["mean_r"] / t["se_nw"]
    return t


def state_x(L: dict, m: pd.DataFrame) -> list:
    """Группы 0…3 по строкам для четырёх состояний (0 — н/д); во всех — только значения, известные на дату d (пороги PIT по ≤ d, месячные состояния — по месяцам до текущего включительно)."""
    d, tp, rv = pd.DatetimeIndex(L["d"]), np.asarray(L["tp"]), L["rv"]
    mi = pd.factorize(d.to_period("M").astype(str))[0]
    sa = pit_group(np.log(L["FA"]))
    sb = pit_group(m["delta_M"].abs().to_numpy(), 3, 12)[mi]
    prev = np.r_[np.nan, (m["n_hclip"] / m["n_rows"].where(m["n_rows"] > 0)).to_numpy(float)[:-1]]
    sc = np.where(np.isnan(prev), 0, np.where(prev > 0, 2, 1))[mi]
    c = np.searchsorted(tp, np.asarray(d), side="right")                 # число строк s с t⁺_s ≤ d_t: RV этих дат известна на d
    x = np.array([np.log(rv[k - 20:k].mean()) if k >= 20 else np.nan for k in c])
    return [sa, sb, sc, pit_group(x)]


def state_table(L: dict, m: pd.DataFrame) -> pd.DataFrame:
    ls, n, rows = L["ls"], len(L["d"]), []
    for nm, g in zip(STN, state_x(L, m)):
        for b in STB:
            qb, tot = float(ls[b].mean()), 100.0 * float(ls[U].mean() - ls[b].mean()) / float(ls[b].mean())
            for i in range(4):
                s = g == i
                if not s.any():
                    continue
                lab = (GC if "(в)" in nm else GL)[i]
                qh, qq = float(ls[U][s].mean()), float(ls[b][s].mean())
                rows.append(dict(state=nm, base=b, group=lab, n=int(s.sum()), qlike_h=qh, qlike_b=qq, delta_abs=qh - qq, delta_pct=100.0 * (qh - qq) / qq, contrib_pp=100.0 * float((ls[U][s] - ls[b][s]).sum()) / (n * qb)))
    t = pd.DataFrame(rows)
    for (sn, b), h in t.groupby(["state", "base"]):
        gap = abs(h["contrib_pp"].sum() - 100.0 * float(ls[U].mean() - ls[b].mean()) / float(ls[b].mean()))
        if not gap <= TOL:
            raise SystemExit("состояния: Σ вкладов групп ≠ Δ (%.3g) для %s, %s — отказ" % (gap, sn, b))
    return t


def md(df: pd.DataFrame, cols: list) -> str:
    f = lambda v: "%.6g" % v if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if isinstance(v, (float, np.floating)) else str(v).replace("|", "\\|"))  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df[cols].itertuples(index=False)]) + "\n"


def _pivot(y: pd.DataFrame, col: str) -> pd.DataFrame:
    p = y[y["kind"].isin(["period", "year_2026"])].pivot(index="period", columns="base", values=col)
    return p.reindex(sorted(p.index, key=lambda s: (s[:4], s))).reset_index()[["period"] + list(BASES)]


def render(o: dict, status: str) -> str:
    t, y, m, nt, sh, cf, cq, st = (o[k] for k in ("DX_TABLE", "DX_YEARS", "DX_NORM", "DX_NORM_TER", "DX_SHAPE", "DX_CLIP", "DX_CLIPQ", "DX_STATE"))
    u1, day = t[t["base"] == U1].iloc[0], t[t["base"] == U1].iloc[0]["day_pp"]
    tr = nt[nt["by"].str.startswith("терциль")]
    best = tr.loc[tr["contrib_pp"].idxmin()]
    top = m[m["active"]].sort_values("sum_d")
    ca = cf[cf["kind"] == "all"].iloc[0]
    out = ["# W9-DX — диагностика W9-U1n по сохранённым рядам (Ж-289 п. 3)\n", "Статус: %s. Без переобучения: только сохранённые ряды W9-U1n, W8-U1, W8-S2n, S-RCK, K2, K3, опора W1-A1; 24.02.2022 из основной оценки не удалена. "
           "Δ = 100·(Q_h − Q_b)/Q_b, минус — W9-U1n лучше; вклад c = 100·Σ(l_h − l_b)/(n·Q_b), Σ c = Δ. Пометка всех срезов: **%s**.\n" % (status, NOTE),
           "## 1. Годы и вклад 24.02.2022 (W9-U1n против U1, S2n, S-RCK, K2, K3)\n", "Основная строка и 2197 дат без 24.02.2022 (p DM — NW лаг %d, односторонний «W9-U1n лучше», без поправки):\n" % int(u1["lag_wo"]),
           md(t, ["base", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "day_pp", "delta_wo_pct", "p_dm_wo", "win_share"]),
           "Вклад дня 24.02.2022 в Δ против U1: %.6g п.п. Вклады лет c_y, п.п.:\n" % day, md(_pivot(y, "contrib_pp"), ["period"] + list(BASES)), "Δ по периодам, %:\n", md(_pivot(y, "delta_pct"), ["period"] + list(BASES)),
           "## 2. Где помогает нормировка (U1n против U1; d_t зависит только от постоянной месяца δ_M)\n", "Пометка: **%s**. Терцили |δ_M| — по всем активным месяцам (ретроспективно); PIT-вариант известного в начале месяца |δ_M| — в разд. 5(б).\n" % NOTE,
           md(nt, ["by", "group", "n_months", "n_rows", "mean_delta", "sum_d", "contrib_pp", "share_of_total", "mean_d_row"]),
           "Терциль |δ_M| с наибольшим выигрышем: «%s» (вклад %.6g п.п., доля %.6g). Месяцев с δ_M < 0: %d из %d активных с обученными строками. Месяц с наибольшим выигрышем: %s (Σ d_t = %.6g); с наибольшим проигрышем: %s (Σ d_t = %.6g).\n" % (
               best["group"], best["contrib_pp"], best["share_of_total"], int(nt[nt["group"].str.startswith("δ_M < 0")]["n_months"].sum()), int(m["n_rows"].gt(0).sum()),
               top.iloc[0]["month"], top.iloc[0]["sum_d"], top.iloc[-1]["month"], top.iloc[-1]["sum_d"]),
           "## 3. Систематическая ошибка формы (r_t = ln(RV/F_U1n))\n", "Пометка: **%s**. PIT — пороги по значениям на датах ≤ d (история ≥ 60 строк; группа 0 — истории меньше); «ретроспективно» — по всей выборке. "
           "Среднее r < 0 ожидаемо даже у несмещённого по QLIKE прогноза (неравенство Йенсена): смотреть различия между группами, а не отличие от нуля.\n" % NOTE,
           md(sh, ["variable", "mode", "group", "n", "mean_r", "se_nw", "t_stat", "qlike_u1n", "qlike_u1"]),
           "## 4. Обрезка\n", "Всего активных строк %d; обрезка h: %d (%.6g); хотя бы одна обрезка z̃: %d (%.6g). Пометка: **%s**. Колонки nclip/nzclip ряда — счётчики месяца (повторены в каждой строке); частоты здесь — по строкам (реконструкция сверена со счётчиками месяца).\n" % (ca["n_rows"], ca["n_hclip"], ca["freq_h"], ca["n_zclip_rows"], ca["freq_z_rows"], NOTE),
           md(cf[cf["kind"] == "year"], list(cf.columns)), md(cq, list(cq.columns)),
           "## 5. Состояния, известные до выпуска прогноза (Δ по группам)\n", "Пометка: **%s**. Все пороги — по прошлому (≤ d); группа н/д — нет значения или истории (< 60 дат / < 12 месяцев).\n" % NOTE, md(st, list(st.columns))]
    return "\n".join(out)
