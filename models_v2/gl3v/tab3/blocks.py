"""Блоки В (В1–В12) и Е (Е1–Е10) из сохранённых рядов: markdown. Удаления (Е6–Е8) — только диагностика; основной результат на полной выборке."""
from __future__ import annotations

import numpy as np

from ..common import m17
from . import calc, regimes, simple, spec

TOL = 1e-9
NO = "нет ряда / нужен расчёт"


def _md(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def _f(x, nd=4) -> str:
    return "—" if x is None or x != x else f"{x:.{nd}f}".replace(".", ",")


def has_simple(res: dict, h: int) -> bool:
    """(142), решение (а): простая версия HAR-J есть, только если её ряд отличается от точной (в манифесте нет роли simple на h = 22 — там строки нет, прочерк)."""
    return res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"]["HAR-J"]["series_id"]


def _split_harj(res: dict, cell_of, exact_of) -> list:
    """Строки по моделям; (142): рядом с гибридом основная строка HAR-J — точная версия, рекомендованная — следующей строкой «HAR-J (простая)» (на h без простой версии — прочерк)."""
    out = []
    for m in spec.MODELS:
        if m == "HAR-J":
            out.append(["HAR-J"] + [exact_of(h) for h in spec.HS])
            out.append([spec.HJR] + [cell_of(m, h) if has_simple(res, h) else "—" for h in spec.HS])
        else:
            out.append([m] + [cell_of(m, h) for h in spec.HS])
    return out


def harj_problems(text: str, res: dict) -> list:
    """(142): в таблицах В2–В6 основная строка HAR-J — точная версия (числа `hjx`), следующая строка — простая: на h1, h5 число ряда роли simple манифеста (независимый счёт, `simple`), на h22 прочерк."""
    bad = []
    has = {h: simple.manifest_has(h) for h in spec.HS}  # независимо от `has_simple`
    orc = simple.oracle()
    s_of = {"В2": lambda r: f"{_f(r['qlike_m17'])} ({_f(r['own_m17'])})", "В3": lambda r: _f(r["qlike_d1"]), "В4": lambda r: _f(r["qlike_m17"], 4),
            "В5": lambda r: _f(r["rmse_e4"], 3), "В6": lambda r: _f(r["mae_e4"], 3)}
    lines = text.split("\n")
    want_of = {"В2": lambda h: f"{_f(res[h]['hjx']['row']['qlike_m17'])} ({_f(res[h]['hjx']['own_m17'])})", "В3": lambda h: _f(res[h]["hjx"]["row"]["qlike_d1"]),
               "В4": lambda h: _f(res[h]["hjx"]["row"]["qlike_m17"], 4), "В5": lambda h: _f(res[h]["hjx"]["row"]["rmse_e4"], 3), "В6": lambda h: _f(res[h]["hjx"]["row"]["mae_e4"], 3)}
    for n, f in want_of.items():
        at = next((i for i, ln in enumerate(lines) if ln.startswith(f"**{n}**")), None)
        rows = [ln for ln in lines[at:at + 12] if ln.startswith("| HAR-J")] if at is not None else []
        want = "| HAR-J | " + " | ".join(f(h) for h in spec.HS) + " |"
        if len(rows) != 2 or rows[0] != want or not rows[1].startswith(f"| {spec.HJR} |"):
            bad.append(f"{n}: основная строка HAR-J не точная версия или нет строки «{spec.HJR}»")
        elif any((c.strip() == "—") != (not has[h]) for h, c in zip(spec.HS, rows[1].strip().strip("|").split("|")[1:])):
            bad.append(f"{n}: в строке «{spec.HJR}» число там, где простой версии нет, или прочерк там, где она есть (на h22 — прочерк)")
        else:
            cells = [c.strip() for c in rows[1].strip().strip("|").split("|")[1:]]
            bad += [f"{n} h{h}: число простой {c} ≠ ряд роли simple манифеста {s_of[n](orc[h])}" for h, c in zip(spec.HS, cells) if has[h] and c != s_of[n](orc[h])]
    return bad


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
    o += _md(["модель"] + [f"h={h}" for h in spec.HS], _split_harj(res, lambda m, h: (f"{_f(res[h]['rows'][m]['qlike_m17'])} ({_f(res[h]['own_m17'][m])})" if m in res[h]["rows"] else "ждёт"),
                                                                 lambda h: f"{_f(res[h]['hjx']['row']['qlike_m17'])} ({_f(res[h]['hjx']['own_m17'])})"))
    o += ["**В3** — исходная годовая агрегация D1 (среднее годовых пулов QLIKE) на общих ключах:", ""]
    o += _md(["модель"] + [f"h={h}" for h in spec.HS], _split_harj(res, lambda m, h: (_f(res[h]["rows"][m]["qlike_d1"]) if m in res[h]["rows"] else "ждёт"),
                                                                 lambda h: _f(res[h]["hjx"]["row"]["qlike_d1"])))
    for n, key, nd, name in (("В4", "qlike_m17", 4, "QLIKE (М17)"), ("В5", "rmse_e4", 3, "RMSE ×10⁴"), ("В6", "mae_e4", 3, "MAE ×10⁴")):
        o += [f"**{n}** — {name} всех моделей (63 значения: `TAB_ITOG_3.8_63.csv`):", ""]
        tbl = [[m] + [(_f(res[h]["rows"][m][key], nd) if m in res[h]["rows"] else "ждёт") for h in spec.HS] for m in spec.MODELS]
        tbl.insert(0, ["HAR-J"] + [_f(res[h]["hjx"]["row"][key], nd) for h in spec.HS])  # (142): рядом с гибридом основная строка HAR-J — точная; рекомендованная — отдельной строкой
        tbl[1][0] = spec.HJR
        tbl[1] = [tbl[1][0]] + [c if has_simple(res, h) else "—" for h, c in zip(spec.HS, tbl[1][1:])]
        o += _md(["модель"] + [f"h={h}" for h in spec.HS], tbl)
    o += ["**В7** — М17 по годам (общие ключи), модели в столбцах:", ""]
    for h in spec.HS:
        cols = []
        for m in (m for m in spec.MODELS if m in res[h]["by_year"]):
            if m == "HAR-J":  # (142): рядом с гибридом основная колонка HAR-J — точная версия; рекомендованная — отдельной колонкой
                cols += [("HAR-J", res[h]["hjx"]["by_year"])] + ([(spec.HJR, res[h]["by_year"][m])] if has_simple(res, h) else [])
            else:
                cols.append((m, res[h]["by_year"][m]))
        o += [f"h = {h}", ""] + _md(["год"] + [c[0] for c in cols], [[y] + [_f(c[1].get(y)) for c in cols] for y in spec.YEARS])
    o += ["**В8** — по 17 бумагам: `TAB_ITOG_B8_TICKERS.csv` (модель, h, бумага, QLIKE бумаги).", ""]
    o += v9(res) + v10()
    rows = []
    for m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
        for h in spec.HS:
            q, g = res[h]["rows"].get(m, {}).get("qlike_m17"), spec.TARGETS[(m, h)]
            if m == "HAR-J" and res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"][m]["series_id"]:  # (142): основная строка — точная, статус цели — в строке рекомендованной
                rows.append([m, h, _f(g, 3), _f(res[h]["hjx"]["row"]["qlike_m17"]), "—", f"точная версия {res[h]['hjx']['meta']['label']}; статус цели — в строке «{spec.HJR}»"])
                rows.append([spec.HJR, h, _f(g, 3), _f(q), "достигнута" if q <= g else "не достигнута", res[h]["meta"][m]["label"]])
                continue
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
