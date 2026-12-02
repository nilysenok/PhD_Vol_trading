"""Блоки В (В1–В12) и Е (Е1–Е10) из сохранённых рядов: markdown. Удаления (Е6–Е8) — только диагностика; основной результат на полной выборке."""
from __future__ import annotations

import numpy as np

from ..common import m17
from . import calc, regimes, spec

TOL = 1e-9
NO = "нет ряда / нужен расчёт"


def _md(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def _f(x, nd=4) -> str:
    return "—" if x is None or x != x else f"{x:.{nd}f}".replace(".", ",")


def _wide(r: dict):
    """Широкая таблица потерь на общих ключах: ключи + QLIKE каждой модели."""
    return r["keys"].assign(**{m: v for m, v in r["ql_rows"].items()}), list(r["ql_rows"])


def v9(res: dict) -> list:
    tab, cnt = regimes.by_regime(res)
    o = ["**В9** — по режимам волатильности (диагностика; PROTOKOL.md разд. 4): режим даты — терциль RV рынка последнего известного дня "
         f"(среднее по бумагам цели h = 1 строк предыдущей сессии календаря); пороги дня — терцили значений до этой даты включительно, история ≥ {regimes.MIN_PAST} дней, раньше — «не определён» "
         "(строки не входят). Режим один на дату для всех h. Значение — М17 в режиме (среднее по 17 бумагам средней потери бумаги в режиме, все годы; не годовая М17), общие ключи.",
         f"Режим считается на общих ключах семи рядов h = 1 ({len(res[1]['keys'])} строк), а не на ключах одного ряда: на своих ключах ряда HAR-J h = 1 метки режимов иные (DEF8 п. 3; `FIX/DEF7_V9.md` п. 1).", ""]
    for h in spec.HS:
        o += [f"h = {h}; строк: низкий {cnt[h][0]}, средний {cnt[h][1]}, высокий {cnt[h][2]}, не определён {cnt[h][3]}", ""]
        o += _md(["модель"] + list(regimes.NAMES), [[m] + [_f(x) for x in v] for m, v in tab[h].items()])
    return o


def v10() -> list:
    return [f"**В10** — по исследовательским циклам: передача: нужен расчёт — ряды каждого цикла каждой модели на общих ключах М17 full; сохранён только ряд версий FIX "
            "(точная / рекомендованная, `TAB3_SNAPSHOT.json`), не ряды циклов; числа циклов на своих ключах и окнах — `SVOD/SVOD.md`, `T4/C*/`, на общие ключи не приведены и здесь не смешиваются. "
            "Нужно: перечень цикл → файл ряда (манифест циклов) и пересчёт `tab3` по нему.", ""]


def v_blocks(res: dict) -> list:
    o = ["## Блок В. Результаты моделей (М17 full, общие ключи; тест 2019 — в TAB_ITOG_3.5)", ""]
    o += ["**В1** — все семь моделей, тест 2019: см. `TAB_ITOG_3.5.md` (подпись: тест 2019, не вне выборки отбора, (58)).", ""]
    o += ["**В2** — М17 full; в скобках — на своих ключах ряда:", ""]
    o += _md(["модель"] + [f"h={h}" for h in spec.HS], [[m] + [(f"{_f(res[h]['rows'][m]['qlike_m17'])} ({_f(res[h]['own_m17'][m])})" if m in res[h]["rows"] else "ждёт") for h in spec.HS] for m in spec.MODELS])
    o += ["**В3** — исходная годовая агрегация D1 (среднее годовых пулов QLIKE) на общих ключах:", ""]
    o += _md(["модель"] + [f"h={h}" for h in spec.HS], [[m] + [(_f(res[h]["rows"][m]["qlike_d1"]) if m in res[h]["rows"] else "ждёт") for h in spec.HS] for m in spec.MODELS])
    for n, key, nd, name in (("В4", "qlike_m17", 4, "QLIKE (М17)"), ("В5", "rmse_e4", 3, "RMSE ×10⁴"), ("В6", "mae_e4", 3, "MAE ×10⁴")):
        o += [f"**{n}** — {name} всех моделей (63 значения: `TAB_ITOG_3.8_63.csv`):", ""]
        tbl = [[m] + [(_f(res[h]["rows"][m][key], nd) if m in res[h]["rows"] else "ждёт") for h in spec.HS] for m in spec.MODELS]
        tbl.insert(1, [spec.HJX] + [_f(res[h]["hjx"]["row"][key], nd) for h in spec.HS])  # R14: сильнейшая HAR-J рядом с гибридом; строка HAR-J — простая (рекомендованная)
        o += _md(["модель"] + [f"h={h}" for h in spec.HS], tbl)
    o += ["**В7** — М17 по годам (общие ключи), модели в столбцах:", ""]
    for h in spec.HS:
        ms = [m for m in spec.MODELS if m in res[h]["by_year"]]
        o += [f"h = {h}", ""] + _md(["год"] + ms, [[y] + [_f(res[h]["by_year"][m].get(y)) for m in ms] for y in spec.YEARS])
    o += ["**В8** — по 17 бумагам: `TAB_ITOG_B8_TICKERS.csv` (модель, h, бумага, QLIKE бумаги).", ""]
    o += v9(res) + v10()
    rows = []
    for m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
        for h in spec.HS:
            q, g = res[h]["rows"].get(m, {}).get("qlike_m17"), spec.TARGETS[(m, h)]
            rows.append([m, h, _f(g, 3), _f(q), "—" if q is None else ("достигнута" if q <= g else "не достигнута"),
                         f"{res[h]['meta'][m]['label']} (канал блока `hybrid` манифеста FIX)" if m == "Гибрид" else ""])
    o += ["**В11** — достижение целей (М17 full, рекомендованные версии, общие ключи):", ""] + _md(["модель", "h", "цель", "М17", "итог", "примечание"], rows)
    rows = []
    for h in spec.HS:
        base = res[h]["rows"]["HAR-J"]["qlike_m17"]
        rows.append([f"h={h}"] + [f"{m}: {calc.rel_adv(r['qlike_m17'], base):+.1f} %" for m, r in res[h]["rows"].items() if m != "HAR-J"])
    o += ["**В12** — относительное преимущество QLIKE к HAR-J (простая, рекомендованная версия), % ((1 − Q/Q_HAR-J)·100; положительное — лучше):", ""] + [", ".join(r) + "  " for r in rows] + [""]
    rows = []
    for h in spec.HS:
        base = res[h]["hjx"]["row"]["qlike_m17"]
        rows.append([f"h={h}"] + [f"{m}: {calc.rel_adv(r['qlike_m17'], base):+.1f} %" for m, r in res[h]["rows"].items() if m != "HAR-J"])
    return o + ["**В12б** — то же к сильнейшей (точной) HAR-J, % (R14: гибрид рядом с сильнейшей версией HAR-J; положительное — лучше):", ""] + [", ".join(r) + "  " for r in rows] + [""]


def e_blocks(res: dict) -> list:
    o = ["## Блок Е. Устойчивость (М17 full; удаления — диагностика, основной результат на полной выборке)", ""]
    for h in spec.HS:
        L, names = _wide(res[h])
        rb = m17.robust(L, names, spec.YEARS, base="HAR-J", tol=TOL)
        o += [f"### h = {h}", ""]
        o += _md(["модель", "Е1 М17 / медиана", "Е2 мин (бумага) / макс (бумага)", "Е3 std", "Е4 лучше/хуже/равно HAR-J, бумаг", "Е5 лет лучше HAR-J"],
                 [[m, f"{_f(r['m17'])} / {_f(r['median'])}", f"{_f(r['min'])} ({r['min_ticker']}) / {_f(r['max'])} ({r['max_ticker']})", _f(r["std"]),
                   "—" if r["n_impr"] is None else f"{r['n_impr']}/{r['n_worse']}/{r['n_eq']}",
                   "—" if m == "HAR-J" else f"{int((r['by_year'] < rb['HAR-J']['by_year']).sum())} из {len(spec.YEARS)}"] for m, r in rb.items()])
        o += ["Е6 (LOTO, диагностика) и Е7 (кризисы, диагностика):", ""]
        o += _md(["модель", "Е6 М17 без бумаги: мин–макс (бумаги)", "без 2020", "без 2022", "только 2020", "только 2022"],
                 [[m, f"{_f(r['loto']['min'])} ({r['loto']['min_ticker']}) – {_f(r['loto']['max'])} ({r['loto']['max_ticker']})"] + [_f(r["crisis"][k]) for k in ("без 2020", "без 2022", "только 2020", "только 2022")] for m, r in rb.items()])
        worst = np.max(np.column_stack([L[m] for m in names]), axis=1)
        keep = worst <= np.quantile(worst, 0.99)
        Lk = L[keep]
        o += [f"Е8 (диагностика): без 1 % строк с наибольшей максимальной потерей по моделям (удалено {int((~keep).sum())} из {len(L)} ключей; одни строки у всех):", ""]
        o += _md(["модель", "М17 без влиятельных", "М17 полная"], [[m, _f(float(m17.m17(m17.per_ticker(Lk, [m], spec.YEARS))[m])), _f(rb[m]["m17"])] for m in names])
        seeds = {m: v for m, v in res[h]["by_seed"].items() if len(v) > 1}
        o += ["Е9 — зёрна обучения (М17 по зёрнам, общие ключи): " + ("; ".join(f"{m}: {', '.join(_f(x) for x in v)}" for m, v in seeds.items()) or "нет ряда с несколькими зёрнами") + ".", ""]
    return o + [f"**Е10** — устойчивость к изменению обучающего окна: передача: нужен расчёт — каждая модель на каждом h при другом окне обучения (скользящее вместо расширяющегося или обрезанное на год) тем же walk-forward, "
            "с регистрацией до счёта; сохранены ряды одного окна обучения, а тест 2019 (обучение ≤ 2018) — другой период оценки, не абляция окна.", ""]


def tickers_rows(res: dict) -> list:
    return [{"модель": m, "h": h, "бумага": t, "QLIKE": float(v)} for h in spec.HS for m, s in res[h]["by_ticker"].items() for t, v in s.items()]
