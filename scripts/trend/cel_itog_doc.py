"""Т-004, Л26: сборка `CEL_ITOG.md` — разделы 0–2, 4, 5 (реестр, открытия, сохранённые ряды) и склейка с разделом 3 (`cel_itog_doc3`). Только чтение файлов; к барам ворот не ходит."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_itog_doc3 as DOC3  # noqa: E402
import cel_itog_doc5 as DOC5  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_run as R  # noqa: E402
import cel_wrt as W  # noqa: E402

f = DOC3.f
ROLES = {1: "главный", 2: "контраст (а): дневные", 3: "главный (G)", 4: "контраст (б)", 5: "главный", 6: "контраст (а): короткие в медвежьем", 7: "контраст (б): без коротких",
         8: "главный", 9: "контраст (а): двойной моментум", 10: "контраст (б): одно правило отбора", 11: "главный", 12: "контраст (а): W", 13: "контраст (б): V",
         14: "главный", 15: "контраст (а): внутренние", 16: "контраст (а): ансамбли", 17: "контраст (б): состояние рынка"}
KRUG = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 3, 8: 4, 9: 4, 10: 4, 11: 5, 12: 5, 13: 5, 14: 6, 15: 6, 16: 7, 17: 7}
SIDES_RU = {"L": "только длинные", "LS": "длинные и короткие"}


def describe(rr, name):
    """Правило одной строкой: таймфрейм, стороны, фильтр, параметры из реестра (`params`)."""
    r = rr.loc[name]
    if name.split("-")[1] == "G":
        return "свои параметры у каждой бумаги (составная точка из точек круга 1, выбор по разработке)"
    filt = "" if r["filt"] == "f0" else f"; фильтр {r['filt']}"
    return f"{r['tf']}; {SIDES_RU[r['sides']]}{filt}; {r['params']}"


def dup_count(rr):
    """Число строк реестра, повторяющих другую строку по определению (`+r7` — пересчёт точки круга 5 по перечню карточки)."""
    return int(sum(n.endswith("+r7") and n[:-3] in set(rr["name"]) for n in rr["name"]))


def sec0(row, dop, best, rate26):
    return [f"**Цель не достигнута.** Лучшая мера пары по {len(dop)} открытиям — {f(float(best['mera_pair_t']) * 100, 1).replace('.', ',')} % (открытие {best['num']}), планка {best['planka_t']}: "
            "Шарп обеих стратегий выше нуля, ступень «мера ≤ 50 %» не взята. Ворота открывались " + str(len(dop)) + " раз; сетки кругов 3–7 строились с оглядкой на ворота (это не контрольная "
            "выборка); годы 2022–2025 до того просмотрены диссертацией и 80 вариантами Т-003; модель не учитывает запрет коротких продаж с 28.02.2022 и стоимость займа; "
            f"ряд ставки диссертации кончается 30.12.2025 (на январь–февраль 2026 протянут вперёд, {f(rate26, 0)} %). Все числа — потолок: подбор и счёт на одних данных, честной половины нет."]


def sec1(rows, dop, rr, ctx):
    out = ["## 1. Семнадцать открытий ворот", "",
           "Ворота: 03.01.2022 … 03.02.2026; шесть показателей — определения карточки (доля прибыльных дней: исправленная `wr_t`, в скобках прежняя); мера и планка — по исправленной доле. "
           "Правило пары: S3 — канал Дончиана, S4 — Supertrend.", "",
           "| № | круг | роль | S3 | S4 | правило S3 | правило S4 | мера пары, % (прежняя) | планка (прежняя) |", "|---|---|---|---|---|---|---|---|---|"]
    for r, d in zip(rows, dop):
        n = int(r["num"])
        out.append(f"| {n} | {KRUG[n]} | {ROLES[n]} | `{r['s3']}` | `{r['s4']}` | {describe(rr, r['s3'])} | {describe(rr, r['s4'])} | "
                   f"{f(float(d['mera_pair_t']) * 100, 1)} ({f(float(r['mera_pair']) * 100, 1)}) | {d['planka_t']} ({r['planka']}) |")
    for s in ("S3", "S4"):
        out += ["", f"### {s}: показатели на разработке (реестр) и на воротах (`vorota.csv`, `vorota_dop.csv`)", "",
                "| № | разр.: Шарп | дох. | экспоз. | сделок/год | просадка | приб. дней | ворота: Шарп | дох. | экспоз. | сделок/год | просадка | приб. дней (прежн.) | отст. Шарп % | отст. дох. % | отст. просадка % | отст. приб. % (t) | мера_t % | Шарп next |",
                "|" + "---|" * 19]
        for r, d in zip(rows, dop):
            x = rr.loc[r[s.lower()]]
            g = lambda k: float(r[f"{s}_{k}"])  # noqa: E731
            lw = W.lag_wr_t(s, float(d[f"{s}_wr_t"]))
            out.append(f"| {r['num']} | {f(x['sharpe'], 3)} | {f(x['ret'])} | {f(x['expo'], 1)} | {f(x['tpy'], 1)} | {f(x['dd'], 1)} | {f(x['wr'], 1)} | {f(g('sharpe'), 3)} | {f(g('ret'))} | "
                       f"{f(g('expo'), 1)} | {f(g('tpy'), 1)} | {f(g('dd'), 1)} | {f(float(d[f'{s}_wr_t']), 1)} ({f(g('wr'), 1)}) | {f(g('lag_sharpe') * 100, 1)} | {f(g('lag_ret') * 100, 1)} | "
                       f"{f(g('lag_dd') * 100, 1)} | {f(lw * 100, 1)} | {f(float(d[f'{s}_mera_t']) * 100, 1)} | {f(g('sharpe_next'), 3)} |")
    out += ["", f"Точек разработки: {len(rr)} строк реестра `cel/reestr.csv`, из них разных конфигураций {len(rr) - dup_count(rr)} ({dup_count(rr)} строк `+r7` повторяют точки круга 5 по перечню карточки). "
            f"Открытий ворот: {len(rows)}. Просмотров устойчивости (сдвиги параметров лучшего варианта, `cel/ustoj_prosmotry.csv`): {ctx['n_views']}; в счёт открытий они не входят. "
            "Сделок в год у стратегий с отбором бумаг (веса 1/N) — вход, взвешенный долей позиции (k = 17/N), по определению реестра; на единичную позицию — таблица раздела 3в.", ""]
    return out


def sec2(rows, dop, rr):
    """Разработка против ворот по разным открытым точкам: средний и медианный Шарп и доходность, ранговая корреляция, число точек с Шарпом > 0 на воротах."""
    out = ["## 2. Разработка против ворот по открытым точкам", "",
           "Каждая различная точка — один раз (значения на воротах не зависят от пары). Разработка — реестр (оценка 05.01.2015 … 30.12.2021), ворота — `vorota.csv`.", "",
           "| стратегия | разных точек | Шарп разр.: среднее / медиана | Шарп ворота: среднее / медиана | дох. разр. %: среднее / медиана | дох. ворота %: среднее / медиана | Спирмен (Шарп разр., Шарп ворота) | точек с Шарпом > 0 на воротах |",
           "|---|---|---|---|---|---|---|---|"]
    allx = {}
    for s in ("S3", "S4"):
        seen = {}
        for r in rows:
            seen.setdefault(r[s.lower()], r)
        x = pd.DataFrame([{"name": n, "dev_sh": rr.loc[n, "sharpe"], "dev_ret": rr.loc[n, "ret"], "g_sh": float(r[f"{s}_sharpe"]), "g_ret": float(r[f"{s}_ret"])} for n, r in seen.items()])
        allx[s] = x
        out.append(f"| {s} | {len(x)} | {f(x.dev_sh.mean(), 3)} / {f(x.dev_sh.median(), 3)} | {f(x.g_sh.mean(), 3)} / {f(x.g_sh.median(), 3)} | {f(x.dev_ret.mean())} / {f(x.dev_ret.median())} | "
                   f"{f(x.g_ret.mean())} / {f(x.g_ret.median())} | {f(L.spearman(x.dev_sh, x.g_sh), 3)} | {int((x.g_sh > 0).sum())} из {len(x)} |")
    z = pd.concat(allx.values())
    out.append(f"| S3 и S4 вместе | {len(z)} | {f(z.dev_sh.mean(), 3)} / {f(z.dev_sh.median(), 3)} | {f(z.g_sh.mean(), 3)} / {f(z.g_sh.median(), 3)} | {f(z.dev_ret.mean())} / {f(z.dev_ret.median())} | "
               f"{f(z.g_ret.mean())} / {f(z.g_ret.median())} | {f(L.spearman(z.dev_sh, z.g_sh), 3)} | {int((z.g_sh > 0).sum())} из {len(z)} |")
    a, b = "S3-H1-N50-MN-L-f0+lm63top3wNu", "S3-H1-N100-MN-L-f0+lm63top3wNu"
    ga = next(float(r["S3_sharpe"]) for r in rows if r["s3"] == a)
    gb = next(float(r["S3_sharpe"]) for r in rows if r["s3"] == b)
    out += ["", f"Пара соседей по сетке: S3 канал H1 N50 против N100 под одним отбором «3 сильнейших за 63 сессии»: Шарп на воротах {f(ga, 3)} против {f(gb, 3)}; на разработке "
            f"{f(rr.loc[a, 'sharpe'], 3)} против {f(rr.loc[b, 'sharpe'], 3)} (доходность на воротах {f(float(next(r['S3_ret'] for r in rows if r['s3'] == a)))} % против "
            f"{f(float(next(r['S3_ret'] for r in rows if r['s3'] == b)))} %). Соседние точки дают противоположный знак Шарпа на воротах.", ""]
    return out


def sec4(rows, dop, rr, saved12, kr):
    """Лучшие по отдельности стратегии среди открытых: по исправленной мере стратегии; для S3 — по сохранённому ряду открытия: короткая сторона и день 24.02.2022."""
    out = ["## 4. Справочно: лучшие по отдельности стратегии среди открытых", ""]
    best = {}
    for s in ("S3", "S4"):
        i = min(range(len(rows)), key=lambda k: (round(float(dop[k][f"{s}_mera_t"]), 9), k))
        best[s] = i
        r, d = rows[i], dop[i]
        out.append(f"- {s}: открытие {r['num']}, `{r[s.lower()]}`: Шарп {f(float(r[f'{s}_sharpe']), 3)}, доходность {f(float(r[f'{s}_ret']), 1)} %, просадка {f(float(r[f'{s}_dd']), 1)} %, "
                   f"доля прибыльных дней {f(float(d[f'{s}_wr_t']), 1)} %, мера_t {f(float(d[f'{s}_mera_t']) * 100, 1)} %.")
    mp = max(float(dop[best["S3"]]["S3_mera_t"]), float(dop[best["S4"]]["S4_mera_t"]))
    out += ["", f"Пара из лучших по отдельности (S3 из открытия {rows[best['S3']]['num']}, S4 из открытия {rows[best['S4']]['num']}) имела бы меру {f(mp * 100, 1)} %; "
            "**она не открывалась и вариантом не является** — это справка о том, какая стратегия сильнее по отдельности.", ""]
    wc, wn = saved12
    rws = L.M.rows_of(wc, *L.WIN)
    ps = L.port_series(wc, rws, kr)
    neg = wc.P[rws] < 0                                                   # бумага-день с короткой средней позицией дня
    wd = L.without_day(ps, L.OUTLIER_DAY)
    short = float((((wc.G[rws] - wc.C[rws]) * neg).sum()) / L.M.NT)
    out += [f"Открытие 12, S3 со сменой стороны по состоянию рынка (`{rows[11]['s3']}`; по сохранённому ряду): Шарп {f(L.sharpe_of(ps['ex'], ps['tot']), 3)}, доходность "
            f"{f(L.ret_of(ps['net']))} %. Дней с короткой позицией хотя бы по одной бумаге (по знаку средней позиции дня): {int(neg.any(axis=1).sum())} из {len(neg)}; вклад коротких бумага-дней в сумму "
            f"дневных доходностей портфеля {f(short * 100, 1)} п.п. из {f(float(ps['net'].sum()) * 100, 1)} п.п. День 24.02.2022 даёт {f(wd['day_pct'], 2)} %; **Шарп без этого дня {f(wd['sharpe'], 3)}** (было {f(L.sharpe_of(ps['ex'], ps['tot']), 3)}). "
            "Запрет коротких продаж с 28.02.2022 и стоимость займа в модели не учтены, поэтому короткая сторона этого ряда нереализуема в том виде, в каком посчитана.", ""]
    return out


def build(rows, dop, num, row, saved, gc, n_views):
    """Полный текст CEL_ITOG.md."""
    import chest_lib as CL
    kr = CL.kr_diss()
    rr = R.read_reestr().set_index("name", drop=False)
    best = dop[num - 1]
    ctx = DOC3.compute(rows, row, saved, gc, kr, CL.read_reestr(), rr)
    ctx["n_views"] = n_views
    saved12 = L.load_pair(12, rows[11], R.CEL / "vorota")["S3"]
    out = ["# CEL_ITOG — итог Т-004: цель подхода A при изменённых правилах стратегий (генерируется `scripts/trend/cel.py --itog`, не править руками)", "",
           "## 0. Оговорки", "", *sec0(row, dop, best, ctx["rate26"]), "", *sec1(rows, dop, rr, ctx), *sec2(rows, dop, rr),
           *DOC3.sec3(rows, row, rr, ctx, gc), *sec4(rows, dop, rr, saved12, kr), *DOC5.sec5(rows, dop, rr)]
    return "\n".join(out) + "\n"
