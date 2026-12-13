"""Т-004, Л24: генерация CEL_KRUG6.md из реестра (круги 1–6, столбцы wr_t, mera_t, K_t), ручного текста `cel/vyvody_krug6.md` и `cel/vybor_krug6.json` (доли отбора бумаг названных точек).
Названные варианты по правилу карточки («Круг 6»): главный — лучшая по сумме K_t пара среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–6, имеющих соседей, если пара не открывалась
(список открытых — первые 10 строк `cel/vorota.csv` (имена) и три пары круга 5 `OPEN5`, зафиксированы здесь: новые открытия документ не меняют); контраст (а) — лучшая по сумме K_t пара
«внутренних» точек круга 6 (`cel_grid6.is_inner`); контраст (б) не назначается. Таблицы карты «параметры × мера» и таблица исправления wr_t — в `cel_doc6b`."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc6b as DB  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_grid6 as G6  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC6 = R.CEL.parent / "CEL_KRUG6.md"
VYVODY6 = R.CEL / "vyvody_krug6.md"
VYBOR6 = R.CEL / "vybor_krug6.json"
ROLE_MAIN, ROLE_A = "главный (круги 1–6)", "контраст (а): внутренняя точка плато"
OPEN5 = (("S3-H1-N50-MN-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top1wNu"),                       # три пары круга 5 (CEL_KRUG5.md, «Названные варианты»): главный, (а) W, (б) V
         ("S3-H1-N50-MN-L-f0+sw200top3wNu", "S4-H4-p40-m3-L-f0+sw200top2wNu"),
         ("S3-H1-N50-MN-L-f0+dm63a63top2wNu", "S4-H4-p40-m3-L-f0+dm63a126top2wNu"))
HEAD6 = ["точка", "круг", "tf", "Шарп", "дох. %/год", "экспоз. %", "сделок/год", "просадка %", "просадка портфеля %", "приб. дней % (wr_t / прежн.)", "отст. Шарп %", "отст. дох. %",
         "отст. просадка %", "отст. приб. % (t)", "мера_t %", "K_t %", "Шарп 2015–18 / 2019–21", "Шарп next", "дох. next %", "допуск"]


def opened6(path=V.VOROTA):
    """Открытые пары на момент названия вариантов круга 6: первые 10 строк `vorota.csv` (только имена) и `OPEN5`."""
    return V.opened_pairs(6, path) + list(OPEN5)


def row6(r):
    dp = r.get("dd_port")
    return [r["name"], int(r["krug"]), r["tf"], f"{r['sharpe']:.3f}", f"{r['ret']:.2f}", f"{r['expo']:.1f}", f"{r['tpy']:.1f}", f"{r['dd']:.1f}", "—" if pd.isna(dp) else f"{dp:.1f}",
            f"{r['wr_t']:.1f} / {r['wr']:.1f}", DOC.pct(r["lag_sharpe"]), DOC.pct(r["lag_ret"]), DOC.pct(r["lag_dd"]), DOC.pct(r["lag_wr_t"]), DOC.pct(r["mera_t"]), DOC.pct(r["K_t"]),
            f"{r['sharpe_h1']:.3f} / {r['sharpe_h2']:.3f}", f"{r['sharpe_next']:.3f}", f"{r['ret_next']:.2f}", "да" if r["admitted"] else "нет"]


@functools.lru_cache(maxsize=None)
def has_nb(name):
    p = G.by_name().get(name)
    if p is not None:
        return bool(G.neighbours(p))
    return bool(any(g.neighbours_names(name) for g in (G2, G3, G4, G5, G6)))


def ranked(df, strat, where=None, need_nb=True):
    """Допущенные точки стратегии (круги 1–6) по K_t, затем проще (меньше условий), затем меньший номер; need_nb — только имеющие соседей."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    if need_nb:
        d = d[[has_nb(n) for n in d["name"]]]
    if where is not None:
        d = d[where.loc[d.index]]
    allp = G6.all_by_name6()
    return d.assign(kk=d["K_t"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def main_pair(df, opened):
    """Лучшая пара: сумма K_t по первым 10 × 10 точкам S3 и S4 с соседями; открывавшиеся ранее пары пропускаются."""
    a3, a4 = ranked(df, "S3"), ranked(df, "S4")
    cand = sorted(((x["K_t"] + y["K_t"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def inner_pair(df, opened):
    """Контраст (а): лучшая по сумме K_t пара допущенных «внутренних» точек круга 6 (S3 и S4); при равенстве — проще, затем меньшие номера; открывавшиеся пары пропускаются."""
    d = df[(df["krug"] == 6) & df["admitted"] & df["name"].map(G6.is_inner)]
    allp = G6.all_by_name6()
    cand = sorted((round(x["K_t"] + y["K_t"], 9), allp[x["name"]].complexity() + allp[y["name"]].complexity(), x["num"], y["num"], x["name"], y["name"])
                  for _, x in d[d["strat"] == "S3"].iterrows() for _, y in d[d["strat"] == "S4"].iterrows())
    return next(((c[4], c[5]) for c in cand if (c[4], c[5]) not in opened), None)


def named6(df, opened=()):
    """{роль: (S3, S4)}; контраст, совпавший с главным, не называется; контраста (б) в круге 6 нет."""
    out, op = {}, set(map(tuple, opened))
    mp = main_pair(df, op)
    if mp:
        out[ROLE_MAIN] = mp
    ip = inner_pair(df, op)
    if ip and ip != out.get(ROLE_MAIN):
        out[ROLE_A] = ip
    return out


def absent6(df):
    d = df[(df["krug"] == 6) & df["admitted"] & df["name"].map(G6.is_inner)]
    n = [int((d["strat"] == s).sum()) for s in ("S3", "S4")]
    return f"допущенных внутренних точек круга 6: S3 {n[0]}, S4 {n[1]}" if min(n) == 0 else "пара совпала с главным либо уже открывалась"


def family_rows(df, fam):
    """Строки таблицы семейства в порядке номеров; перед первой точкой новой основы — строка «основа без отбора», если она есть в реестре."""
    rows, last, names = [], None, set(df["name"])
    for _, r in df[(df["krug"] == 6) & (df["fam"] == fam)].iterrows():
        if r["base"] != last:
            last = r["base"]
            if last in names:
                b = row6(df[df["name"] == last].iloc[0])
                rows.append(["основа без отбора: " + b[0]] + b[1:])
        rows.append(row6(r))
    return rows


RULES = [
    "- Рынок и движок — круга 4: дневные бары собраны из часовых (10…18), сигнал основы — `cel_strat2` (S3: канал N, выход M; S4: Supertrend p × m; AC — вход на часовых по дневным уровням, "
    "`cel_strat2.s3_mtf_arrays` / `s4_mtf_state`, как семейство F круга 2, без фильтра), веса 1/N: k = 17/N к позиции отобранной бумаги, сумма |весов| ≤ 1, плечо не используется.",
    "- Отбор — как M круга 4 при Lm = 63: N бумаг с наибольшей доходностью за 63 сессии (по закрытиям до предыдущей сессии включительно), пересмотр в первую сессию месяца; остальные вне рынка. Только длинные.",
    "- Столбцы таблиц: «приб. дней %» — исправленная доля (wr_t: среднее по бумагам, у которых в окне были дни в позиции; рядом после «/» — прежняя, с нулём у бумаги, ни разу не бывшей в позиции); "
    "отставания и мера — `mera_t`; K_t — среднее mera_t по точке и соседям решётки. Шарп, доходность, просадка, допуск — без изменений определения. Просадка — по правилу карточки "
    "(среднее по 17 бумагам просадок единичной позиции), рядом справочно просадка портфеля.",
    "- Перечень карточки — 111 точек (AA 57, AB 36, AC 18), итог карточки совпадает с перечнем. Узлы круга 4 (`…+lm63top{2,3,4}wNu` у H4 p40 m3, H1 p50 m6, H1 N50 M=N, H1 N100 M=N/2) в круг 6 не входят, "
    "но стоят в решётках как соседи. Соседи — только внутри решётки (одно семейство основ, один ТФ, тип M фиксирован): AA — p, m, число бумаг; AB — N канала (M масштабируется) и число бумаг; "
    "AC — m (S4) или N канала (S3) и число бумаг. K_t узлов круга 4 и более ранних точек считается по их прежним соседям (решётки кругов 1–5), не по решётке круга 6.",
    "- «Внутренняя» точка: у каждого числового параметра стратегии есть сосед с обеих сторон решётки, число бумаг N = 3 (AC по m и по N канала имеет два значения — внутренних точек нет). "
    "Контраст (а) называется среди точек круга 6 (узлы круга 4 в контраст не идут); контраст (б) карточка круга 6 не назначает.",
    "- Главный вариант — лучшая по сумме K_t пара среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–6, имеющих соседей; открывавшиеся ранее пары пропускаются: первые 10 строк `cel/vorota.csv` "
    "(только имена) и три пары круга 5, зафиксированные в коде (`cel_doc6.OPEN5`); при равенстве K_t — проще (меньше условий), затем меньший номер.",
]


def render(df, vyvody, vybor, root=R.CEL, opened=()):
    d6 = df[df["krug"] == 6]
    nm = named6(df, opened)
    out = ["# CEL_KRUG6 — круг 6, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек круга 6 — {len(d6)} (реестр `cel/reestr.csv`, номера "
           f"{int(d6['num'].min())}–{int(d6['num'].max())}), допущено {int(d6['admitted'].sum())}. Ворота этим кругом НЕ открывались. Шарп — избыточный, портфель с весами 1/N, ставка — "
           "фактическая ключевая. Мера, отставание по доле прибыльных дней и K — с исправленной долей (`wr_t`, «Уточнения 4»). Проценты — доли цели, не bps. Точки — только длинные, "
           "отбор 63 сессии, веса 1/N.", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    out += [DOC.table(["роль"] + HEAD6, [[role] + row6(df[df["name"] == n].iloc[0]) for role, pair in nm.items() for n in pair]), ""]
    out += [f"- {ROLE_A}: не назван — {absent6(df)}." if ROLE_A not in nm else "- Контраст (б) в круге 6 не назначается (карточка).", "",
            "- Главный вариант — лучшая пара по сумме K_t среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–6, имеющих соседей; пары, открытые к моменту названия (10 строк `cel/vorota.csv` "
            "и три пары круга 5), пропускаются; при равенстве K_t — проще, затем меньший номер. Контраст (а) — лучшая по сумме K_t пара допущенных «внутренних» точек круга 6.", ""]
    for strat in ("S3", "S4"):
        top = ranked(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K_t допущенных точек среди кругов 1–6 (имеющих соседей)", "", DOC.table(HEAD6, [row6(r) for _, r in top.iterrows()]), ""]
    for fam, ru in G6.FAMILY_RU6.items():
        out += [f"## Семейство {fam}. {ru} ({int((d6['fam'] == fam).sum())} точек)", "", DB.family_summary(df, fam), "", DOC.table(HEAD6, family_rows(df, fam)), ""]
    out += DB.maps_text(df)
    names = sorted({n for pair in nm.values() for n in pair})
    yrs = [[n] + [f"{v:.3f}" for v in DOC.by_year(n, root)] for n in names]
    out += ["## Шарп по годам (close; названные точки; по сохранённым рядам)", "", DOC.table(["точка"] + [str(y) for y in DOC.YEARS] + ["2015–2021"], yrs), ""]
    out += DB.shares_text(names, vybor)
    out += DB.wrt_text(df)
    out += ["## Правила и данные круга 6", "", *RULES, ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug6.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    vy = (root / "vyvody_krug6.md").read_text(encoding="utf-8") if (root / "vyvody_krug6.md").exists() else ""
    vb = json.loads((root / "vybor_krug6.json").read_text(encoding="utf-8")) if (root / "vybor_krug6.json").exists() else {}
    return render(df, vy, vb, root, opened6() if opened is None else opened)
