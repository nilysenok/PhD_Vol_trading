"""Т-004, Л25: генерация CEL_KRUG7.md из реестра (круги 1–7, столбцы wr_t, mera_t, K_t), ручного текста `cel/vyvody_krug7.md` и `cel/vol_krug7.json` (годовая волатильность портфеля, справочно).
Названные варианты по правилу карточки («Круг 7»): главный — лучшая по сумме K_t пара среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–7, имеющих соседей, если пара не открывалась
(список открытых — первые 13 строк `cel/vorota.csv` (имена) и две пары круга 6 `OPEN6`, зафиксированы здесь: новые открытия документ не меняют); контраст (а) — лучшая по сумме K_t допущенная
пара среди ансамблей (AD, AE, AG); контраст (б) — лучшая по сумме K_t допущенная пара семейства AF. Таблицы эффекта ансамбля — в `cel_doc7b`."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc6 as DOC6  # noqa: E402
import cel_doc7b as DB  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_grid6 as G6  # noqa: E402
import cel_grid7 as G7  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC7 = R.CEL.parent / "CEL_KRUG7.md"
VYVODY7 = R.CEL / "vyvody_krug7.md"
VOL7 = R.CEL / "vol_krug7.json"
ROLE_MAIN, ROLE_A, ROLE_B = "главный (круги 1–7)", "контраст (а): ансамбли (AD, AE, AG)", "контраст (б): состояние рынка (AF)"
OPEN6 = (("S3-H1-N50-MN-L-f0+lm126top2wNu", "S4-H1-p200-m4-L-f0+lm63top2wNu"),                       # две пары круга 6 (CEL_KRUG6.md, «Названные варианты»): главный и контраст (а)
         ("S3-H1-N100-MN-L-f0+lm63top3wNu", "S4-H1-p100-m6-L-f0+lm63top3wNu"))
HEAD7 = DOC6.HEAD6[:9] + ["вол. портфеля %/год"] + DOC6.HEAD6[9:]


def opened7(path=V.VOROTA):
    """Открытые пары на момент названия вариантов круга 7: первые 13 строк `vorota.csv` (только имена) и `OPEN6`."""
    return V.opened_pairs(7, path) + list(OPEN6)


def row7(r, vol):
    x = DOC6.row6(r)
    x.insert(9, f"{vol[r['name']]:.1f}" if r["name"] in vol else "—")
    return x


@functools.lru_cache(maxsize=None)
def has_nb(name):
    p = G.by_name().get(name)
    if p is not None:
        return bool(G.neighbours(p))
    return bool(any(g.neighbours_names(name) for g in (G2, G3, G4, G5, G6, G7)))


def ranked(df, strat, where=None, need_nb=True):
    """Допущенные точки стратегии (круги 1–7) по K_t, затем проще (меньше условий), затем меньший номер; need_nb — только имеющие соседей."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    if need_nb:
        d = d[[has_nb(n) for n in d["name"]]]
    if where is not None:
        d = d[where.loc[d.index]]
    allp = G7.all_by_name7()
    return d.assign(kk=d["K_t"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def main_pair(df, opened):
    """Лучшая пара: сумма K_t по первым 10 × 10 точкам S3 и S4 с соседями; открывавшиеся ранее пары пропускаются."""
    a3, a4 = ranked(df, "S3"), ranked(df, "S4")
    cand = sorted(((x["K_t"] + y["K_t"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def fam_pair(df, opened, fams):
    """Лучшая по сумме K_t допущенная пара (S3, S4) среди точек круга 7 семейств fams; при равенстве — проще, затем меньшие номера; открывавшиеся пары пропускаются."""
    d = df[(df["krug"] == 7) & df["admitted"] & df["fam"].isin(fams)]
    allp = G7.all_by_name7()
    cand = sorted((round(x["K_t"] + y["K_t"], 9), allp[x["name"]].complexity() + allp[y["name"]].complexity(), x["num"], y["num"], x["name"], y["name"])
                  for _, x in d[d["strat"] == "S3"].iterrows() for _, y in d[d["strat"] == "S4"].iterrows())
    return next(((c[4], c[5]) for c in cand if (c[4], c[5]) not in opened), None)


def named7(df, opened=()):
    """{роль: (S3, S4)}; контраст, совпавший с главным, не называется."""
    out, op = {}, set(map(tuple, opened))
    mp = main_pair(df, op)
    if mp:
        out[ROLE_MAIN] = mp
    for role, fams in ((ROLE_A, ("AD", "AE", "AG")), (ROLE_B, ("AF",))):
        p = fam_pair(df, op, fams)
        if p and p != out.get(ROLE_MAIN):
            out[role] = p
    return out


def absent7(df, fams):
    d = df[(df["krug"] == 7) & df["admitted"] & df["fam"].isin(fams)]
    n = [int((d["strat"] == s).sum()) for s in ("S3", "S4")]
    return f"допущенных точек семейства: S3 {n[0]}, S4 {n[1]}" if min(n) == 0 else "пара совпала с главным либо уже открывалась"


RULES = [
    "- Рынок и движок — круга 4: дневные бары собраны из часовых (10…18), сигнал основы — `cel_strat2` (S3: канал N, выход M = N; S4: Supertrend p × m), только длинные, без фильтра; AF — правила W и X "
    "круга 5 (`cel_sel5`, SMA 200 индекса, окно 63). Веса — доли 1/N: позиция = состояние × вес × 17, сумма |весов| ≤ 1, плечо не используется.",
    "- AD: в первую сессию месяца для каждого окна набора отбираются N сильнейших (доходность за окно по закрытиям до предыдущей сессии включительно); вес бумаги — среднее по окнам весов 1/N "
    "(отобранная не всеми окнами получает долю); сумма весов = 1 (пока у всех окон есть история на N бумаг; окно без истории даёт деньги). Окна: E1 {63, 126}, E2 {63, 126, 252}, E3 {21, 63, 126}.",
    "- AE: отбор по окну 63; позиция отобранной бумаги = среднее состояний (0 / 1) по наборам параметров × 1/N; сделка — вход из нуля средней позиции; комиссия 0,05 % — на |Δ средней позиции| × вес "
    "(встречные изменения наборов гасятся). AG: веса AD (E2) × средняя позиция AE (P4 у S3, P6 у S4).",
    "- Столбцы таблиц: «приб. дней %» — исправленная доля (wr_t; рядом после «/» — прежняя); отставания и мера — `mera_t`; K_t — среднее mera_t по точке и соседям решётки (шаг по числу бумаг N внутри "
    "семейства, основы и набора; AF — как у W, X, только по N). Просадка — по правилу карточки (среднее по 17 бумагам просадок единичной позиции), рядом — просадка портфеля. «Вол. портфеля» — "
    "годовая волатильность портфеля 1/17 после комиссии, справочно (не показатель карточки).",
    "- Перечень карточки — 70 точек (AD 36, AE 12, AF 16, AG 6), итог карточки совпадает с перечнем. Четыре точки AF на основе S3 H1 N50 M=N уже были посчитаны в круге 5 (`…+sw200top{2,3}wNu`, "
    "`…+cs200top{2,3}wNu`): перечень исполнен буквально — они пересчитаны как новые точки с суффиксом `+r7`; числа совпадают с кругом 5 (проверено сверкой реестра), K_t отличается (соседи AF — только по N).",
    "- Главный вариант — лучшая по сумме K_t пара среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–7, имеющих соседей; открывавшиеся ранее пары пропускаются: первые 13 строк `cel/vorota.csv` "
    "(только имена) и две пары круга 6, зафиксированные в коде (`cel_doc7.OPEN6`: главный и контраст (а) круга 6); при равенстве K_t — проще (меньше условий), затем меньший номер.",
]


def render(df, vyvody, vol, root=R.CEL, opened=()):
    d7, nm = df[df["krug"] == 7], named7(df, opened)
    out = ["# CEL_KRUG7 — круг 7, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек круга 7 — {len(d7)} (реестр `cel/reestr.csv`, номера "
           f"{int(d7['num'].min())}–{int(d7['num'].max())}), допущено {int(d7['admitted'].sum())}. Ворота этим кругом НЕ открывались. Шарп — избыточный, портфель с весами 1/N, ставка — "
           "фактическая ключевая. Мера, отставание по доле прибыльных дней и K — с исправленной долей (`wr_t`). Проценты — доли цели, не bps. Только длинные (AF-W — и короткие по слабейшим), "
           "ансамбли окон отбора (AD), параметров (AE), оба (AG), состояние рынка на новых основах (AF).", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    out += [DOC.table(["роль"] + HEAD7, [[role] + row7(df[df["name"] == n].iloc[0], vol) for role, pair in nm.items() for n in pair]), ""]
    out += [f"- {role}: не назван — {absent7(df, fams)}." for role, fams in ((ROLE_A, ("AD", "AE", "AG")), (ROLE_B, ("AF",))) if role not in nm]
    out += ["- Главный вариант — лучшая пара по сумме K_t среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–7, имеющих соседей; пары, открытые к моменту названия (13 строк `cel/vorota.csv` "
            "и две пары круга 6), пропускаются; при равенстве K_t — проще, затем меньший номер. Контраст (а) — лучшая по сумме K_t допущенная пара среди AD, AE, AG; контраст (б) — то же среди AF.", ""]
    for strat in ("S3", "S4"):
        top = ranked(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K_t допущенных точек среди кругов 1–7 (имеющих соседей)", "", DOC.table(HEAD7, [row7(r, vol) for _, r in top.iterrows()]), ""]
    for fam, ru in G7.FAMILY_RU7.items():
        d = d7[d7["fam"] == fam]
        out += [f"## Семейство {fam}. {ru} ({len(d)} точек)", "", family_summary(d), "",
                "Строки «рядом» — точки без этого ансамбля при том же N (основа, члены набора параметров; у AG — ещё AD (E2) и AE), из реестра; в таблицах повторяются один раз.", "",
                DOC.table(HEAD7, DB.family_rows(df, fam, lambda r, ref: (["рядом: " + r["name"]] + row7(r, vol)[1:]) if ref else row7(r, vol))), ""]
    out += DB.effect_text(df, vol)
    names = sorted({n for pair in nm.values() for n in pair})
    out += ["## Шарп по годам (close; названные точки; по сохранённым рядам)", "",
            DOC.table(["точка"] + [str(y) for y in DOC.YEARS] + ["2015–2021"], [[n] + [f"{v:.3f}" for v in DOC.by_year(n, root)] for n in names]), ""]
    out += ["## Правила и данные круга 7", "", *RULES, ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug7.md`, ещё не написан)", ""]
    return "\n".join(out)


def family_summary(d):
    """Одна строка: число точек, допущено, мера_t ≤ 10 / 20 / 50 %, лучшая по мере_t."""
    b = d.sort_values(["mera_t", "num"]).iloc[0]
    return (f"Вывод по разработке: точек {len(d)}, допущено {int(d['admitted'].sum())}; мера_t ≤ 10 % у {int((d['mera_t'] <= 0.10).sum())}, ≤ 20 % у {int((d['mera_t'] <= 0.20).sum())}, "
            f"≤ 50 % у {int((d['mera_t'] <= 0.50).sum())}; наименьшая мера_t — {b['name']} ({DOC.pct(b['mera_t'])} %, Шарп {b['sharpe']:.3f}).")


def build(df, root=R.CEL, opened=None):
    vy = (root / "vyvody_krug7.md").read_text(encoding="utf-8") if (root / "vyvody_krug7.md").exists() else ""
    vol = json.loads((root / "vol_krug7.json").read_text(encoding="utf-8")) if (root / "vol_krug7.json").exists() else {}
    return render(df, vy, vol, root, opened7() if opened is None else opened)
