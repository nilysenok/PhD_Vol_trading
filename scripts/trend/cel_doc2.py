"""Т-004, Л20: генерация CEL_KRUG2.md из реестра (кругов 1–2), `cel/dannye_krug2.json` (покрытие M10, справка G) и ручного текста `cel/vyvody_krug2.md`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC2 = R.CEL.parent / "CEL_KRUG2.md"
DANNYE2 = R.CEL / "dannye_krug2.json"
VYVODY2 = R.CEL / "vyvody_krug2.md"
HEAD2 = ["точка", "круг", "tf", "Шарп", "дох. %/год", "экспоз. %", "сделок/год", "просадка %", "приб. дней %", "отст. Шарп %", "отст. дох. %", "отст. просадка %",
         "отст. приб. %", "мера %", "K %", "Шарп 2015–18 / 2019–21", "Шарп next", "дох. next %", "допуск"]
LAGS = (("lag_sharpe", "Шарп"), ("lag_ret", "доходность"), ("lag_dd", "просадка"), ("lag_wr", "доля прибыльных"))


def get(df, name):
    return df[df["name"] == name].iloc[0]


def row2(r):
    x = DOC.point_row(r)
    return [x[0], int(r["krug"]), *x[1:], "да" if r["admitted"] else "нет"]


def ref_base(r, names):
    """Ближайшая точка круга 1 для семейств без своей базы (A, F, G, H): тот же сигнал на другом краю сетки / на дневных барах."""
    a, b, f, s = int(r["a"]), int(r["b"]), r["filt"], r["strat"]
    cand = []
    if r["fam"] == "A" and s == "S3":
        n, tf = (100, "H1") if r["tf"] == "H1" else (800, "H1")
        cand = [G.Point("S3", tf, n, b, False, f).name]
    elif r["fam"] == "A":
        cand = [G.Point("S4", "D" if r["tf"] == "D" else "H1", 10 if r["tf"] == "D" else 100, b if b in (2, 3, 4, 5) or r["tf"] == "D" else 10, False, f).name]
    elif r["fam"] == "F":
        cand = [G.Point("S3", "D", a, b, False, "f0").name] if s == "S3" else [G.Point("S4", "D", 10, b, False, f).name]
    elif r["fam"] == "H":
        cand = [G.Point("S3", "D", 20, 2, False, "f0").name]
    return next((n for n in cand if n in names), "")


def base_of(r, names):
    b = r["base"]
    return b if isinstance(b, str) and b else ref_base(r, names)


def verdict(df, fam, mera, lag):
    """Вывод по семейству по разработке: доля точек, у которых мера ниже, чем у базы; что изменилось (средняя разность отставаний, п.п.); лучшая точка по K."""
    d = df[(df["krug"] == 2) & (df["fam"] == fam)]
    names = set(df["name"])
    rows = []
    for _, r in d.iterrows():
        bn = base_of(r, names)
        if bn in mera:
            rows.append((r["name"], bn))
    if not rows:
        return "базы для сравнения нет."
    dm = np.array([mera[n] - mera[b] for n, b in rows])
    better = int((dm < -1e-9).sum())
    word = "помогает" if better / len(rows) >= 0.5 else "нет"                     # правило: мера ниже, чем у базы, у половины точек и больше
    chg = {ru: float(np.mean([lag[n][k] - lag[b][k] for n, b in rows])) for k, ru in LAGS}
    best = min(chg, key=chg.get), max(chg, key=chg.get)
    adm = int(d["admitted"].sum())
    bi = int(np.argmin(dm))
    return (f"**{word}**: мера ниже, чем у базы, у {better} из {len(rows)} точек (правило: «помогает» — у половины и больше); допущено {adm} из {len(d)}; средняя разность "
            "отставаний от базы — " + ", ".join(f"{ru} {100 * v:+.1f} п.п." for ru, v in chg.items())
            + f"; в лучшую сторону сильнее всего меняется {best[0]}, в худшую — {best[1]}; наибольшее снижение меры — {rows[bi][0]} "
            f"({100 * mera[rows[bi][0]]:.1f} % против {100 * mera[rows[bi][1]]:.1f} % у базы {rows[bi][1]}).")


def family_table(df, fam):
    d = df[(df["krug"] == 2) & (df["fam"] == fam)]
    names = set(df["name"])
    rows, seen = [], set()
    d = d.assign(_b=[base_of(r, names) for _, r in d.iterrows()])
    for bn, g in d.groupby("_b", sort=False):
        if bn and bn not in seen and bn in names:
            seen.add(bn)
            x = row2(get(df, bn))
            rows.append(["база: " + x[0]] + x[1:])
        rows += [row2(r) for _, r in g.iterrows()]
    return DOC.table(HEAD2, rows)


def best2(df, strat, where=None, skip=()):
    d = df[(df["strat"] == strat) & df["admitted"]]
    if where is not None:
        d = d[where.loc[d.index]]
    if not len(d):
        return None
    allp = G2.all_by_name()
    d = d.assign(kk=d["K"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])
    return d


def main_pair(df, opened):
    """Главный вариант: лучшие по K допущенные точки S3 и S4 среди кругов 1–2; уже открытая пара пропускается — следующая по сумме K среди первых 10 × 10."""
    a3, a4 = best2(df, "S3"), best2(df, "S4")
    if a3 is None or a4 is None:
        return None
    cand = sorted(((x["K"] + y["K"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def named2(df, opened=()):
    out = {}
    mp = main_pair(df, set(opened))
    if mp:
        out["главный (круги 1–2)"] = mp
    en = (df["fam"] == "E") & (df["wts"] == "1/N")
    ga = {s: best2(df, s, en) for s in ("S3", "S4")}
    if all(x is not None for x in ga.values()):
        out["контраст (а): отбор, веса 1/N"] = (ga["S3"].iloc[0]["name"], ga["S4"].iloc[0]["name"])
    g = df[(df["fam"] == "G") & df["admitted"]]
    if set(g["strat"]) == {"S3", "S4"}:
        out["контраст (б): составная G"] = tuple(g.set_index("strat").loc[s, "name"] for s in ("S3", "S4"))
    for role in [r for r in out if r != "главный (круги 1–2)" and out[r] == out.get("главный (круги 1–2)")]:
        del out[role]                                                                  # контраст, совпавший с главным, не называется (как в круге 1)
    plateau = df[~df["fam"].isin(["G", "H"])]                                           # справка: без точек, у которых нет соседей (K = их мера)
    p3, p4 = best2(plateau, "S3"), best2(plateau, "S4")
    if p3 is not None and p4 is not None:
        out["справочно: лучшая пара с плато (без G, H)"] = (p3.iloc[0]["name"], p4.iloc[0]["name"])
    return out


def absent(df, role):
    if role.startswith("контраст (а)"):
        en = (df["fam"] == "E") & (df["wts"] == "1/N")
        n = [int(((df["strat"] == s) & df["admitted"] & en).sum()) for s in ("S3", "S4")]
        if min(n) > 0:
            return "пара совпала с главным"
        return f"у отбора с весами 1/N нет допущенных точек (S3: {n[0]}, S4: {n[1]})"
    g = df[df["fam"] == "G"]
    if bool(g["admitted"].all()):
        return "пара совпала с главным"
    return "составная точка G не допущена: " + "; ".join(f"{r['name']} — Шарп {r['sharpe']:.3f}, половины {r['sharpe_h1']:.3f} / {r['sharpe_h2']:.3f}, next {r['sharpe_next']:.3f}" for _, r in g.iterrows())


def g_text(d):
    lines = []
    for s in ("S3", "S4"):
        i = d["g"][s]
        c, o = i["составная_2019_2021"], i["общая_2019_2021"]
        lines.append(f"- {s}: выбор по 2015–2018 → оценка на 2019–2021: составная — Шарп {c['sharpe']:.3f}, доходность {c['ret']:.2f} %, просадка {c['dd']:.1f} %, доля прибыльных {c['wr']:.1f} %, "
                     f"мера {100 * c['mera']:.1f} %; общая точка, выбранная так же ({i['общая_точка_2015_2018']}) — Шарп {o['sharpe']:.3f}, доходность {o['ret']:.2f} %, "
                     f"просадка {o['dd']:.1f} %, доля прибыльных {o['wr']:.1f} %, мера {100 * o['mera']:.1f} %.")
    return "\n".join(lines)


def m10_text(m):
    yr = "; ".join(f"{y}: {100 * v['share_same']:.1f} %, часовых без 10-минутных {v['without_m10']} из {v['hourly']}" for y, v in m["by_year"].items())
    worst = sorted(m["by_ticker"].items(), key=lambda kv: -kv[1]["without_m10"])[:4]
    return (f"- 10-минутные бары: `moex_discovery/data/final_v6/candles_10m/stocks/<бумага>.parquet` (`timestamp`), режим торгов — бары с часом 10…18 (как у часовых рядов; "
            f"без 9:50 и вечерней сессии), обрез ≤ 30.12.2021 при чтении; баров {m['m10_bars']}, {m['m10_first']} … {m['m10_last']}.\n"
            f"- Часовой бар = агрегат 10-минутных баров того же часа: на покрытых часах закрытия совпадают в {100 * m['share_close_same_of_covered']:.2f} % "
            f"({m['hourly_bars']} часовых баров, из них без 10-минутных {m['hourly_without_m10']}). По годам (доля совпадений закрытий; часовых баров без 10-минутных): {yr}. "
            "Больше всего часовых баров без 10-минутных: " + ", ".join(f"{t} {v['without_m10']} из {v['hourly']}" for t, v in worst) + ". 10-минутные бары есть за весь 2014–2021; "
            "точки M10 считаются на том, что есть (дыры у бумаг — пропущенные бары).")


def render(df, dannye, vyvody, root=R.CEL, opened=()):
    d1, d2 = df[df["krug"] == 1], df[df["krug"] == 2]
    mera = dict(zip(df["name"], df["mera"]))
    lag = {r["name"]: {k: r[k] for k, _ in LAGS} for _, r in df.iterrows()}
    nm = named2(df, opened)
    out = ["# CEL_KRUG2 — круг 2, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек круга 2 — {len(d2)} (реестр `cel/reestr.csv`, номера "
           f"{int(d2['num'].min())}–{int(d2['num'].max())}), допущено {int(d2['admitted'].sum())}. Ворота НЕ открывались (`cel/vorota.csv`). Шарп — избыточный, портфель 1/17 "
           "(для весов 1/N — по портфелю с этими весами), ставка — фактическая ключевая. Проценты — доли цели, не bps. Все точки круга 2 — только длинные.", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    rows = [[role] + row2(get(df, n)) for role, pair in nm.items() for n in pair]
    out += [DOC.table(["роль"] + HEAD2, rows), ""]
    out += [f"- {role}: не назван — {absent(df, role)}." for role in ("контраст (а): отбор, веса 1/N", "контраст (б): составная G") if role not in nm]
    out += ["- K у точек G и H — их собственная мера (у них нет соседей по числовому параметру, плато не усредняется); «справочно: лучшая пара с плато» — не роль правила, а "
            "строка для сравнения без G и H."]
    out += ["- Главный вариант — лучшие по K допущенные точки S3 и S4 среди кругов 1–2; при равенстве K — проще (меньше условий), затем меньший номер.", ""]
    for strat in ("S3", "S4"):
        top = best2(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K допущенных точек среди кругов 1–2", "", DOC.table(HEAD2, [row2(r) for _, r in top.iterrows()]), ""]
    for fam, ru in G2.FAMILY_RU.items():
        n = int((d2["fam"] == fam).sum())
        out += [f"## Семейство {fam}. {ru} ({n} точек)", "", "Вывод по разработке: " + verdict(df, fam, mera, lag), "", family_table(df, fam), ""]
    out += ["## G: справочная проверка внутри разработки", "", g_text(dannye), ""]
    out += ["## Данные и правила круга 2", "", m10_text(dannye["m10"]), "", *RULES, ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug2.md`, ещё не написан)", ""]
    return "\n".join(out)


RULES = [
    "- Движок: позиция после закрытия бара t — по барам ≤ t; уровни старшего ТФ (семейство F, канал L у S4) — по завершённым дням строго раньше дня бара; отбор бумаг месяца — по данным "
    "до предыдущей сессии включительно (первая сессия месяца по календарю дней). Элементы работают на нефильтрованном состоянии, фильтр SMA накладывается сверху (как в круге 1).",
    "- После ДОПОЛНИТЕЛЬНОГО выхода (стоп, время, канал L) новый вход — только после того, как условие входа хоть раз погасло. Частичный выход — половина позиции при прибыли "
    "k × ATR (ATR на баре входа) от цены входа (закрытие бара входа); комиссия — за |Δ позиции|, то есть за половину позиции при частичном выходе.",
    "- Подтверждение S3: c закрытий подряд выше уровня первого пробоя (уровень фиксируется на первом закрытии выше максимума N баров); объём — объём бара пробоя выше 1,5 × среднего "
    "объёма N предыдущих баров. Подтверждение S4: направление вверх держится c баров подряд.",
    "- Веса 1/N: отобранная бумага получает вес 1/N (k = 17/N к позиции бумаги в расчёте «среднее по 17»), сумма весов ≤ 1. Доходность и экспозиция — средние с этими весами; "
    "просадка — среднее по бумагам просадок её взвешенного вклада (не просадка портфеля), поэтому для 1/N она заметно глубже; сделок в год — входы с весом.",
    "- Прибыльные на окне: если истории меньше W сессий (2014 — начало данных), окно усекается до имеющейся; сумма ≤ 0 — бумага вне рынка.",
    "- F, S4: границы Supertrend (p = 10, m) считаются по дневным барам; переворот проверяется по часовым закрытиям против границ последнего завершённого дня "
    "(вверх — выше верхней границы, вниз — ниже нижней), состояние переходит через дни; до первого переворота вверх — вне рынка.",
    "- G: на каждую бумагу — точка «только длинные» круга 1 с наименьшей мерой бумаги (четыре показателя по её ряду) на 2015–2021; выбор — `cel/g_vybor.json`. "
    "Выбор по тем же данным, где считаем, — подгонка: цифра G — потолок, не оценка.",
    "- Сетка круга 2 — 141 точка по перечню карточки (A 38, B 34, C 12, D 12, E 32, F 10, G 2, H 1); карточка называет 133 — расхождение перечня и итога (8 точек) записано в отчёт.",
]


def build(df, root=R.CEL, opened=None):
    dannye = json.loads((root / "dannye_krug2.json").read_text(encoding="utf-8"))
    vy = (root / "vyvody_krug2.md").read_text(encoding="utf-8") if (root / "vyvody_krug2.md").exists() else ""
    if opened is None:
        opened = [(r["s3"], r["s4"]) for r in V.read_rows(V.VOROTA)]
    return render(df, dannye, vy, root, opened)
