"""Т-004, Л23: генерация CEL_KRUG5.md из реестра (круги 1–5), ручного текста `cel/vyvody_krug5.md` и `cel/storona_krug5.json` (доля дней медвежьего состояния рынка по годам и вклад длинной и
короткой сторон точек W). Названные варианты по правилу карточки («Круг 5»): главный — лучшие по K допущенные точки S3 и S4 среди кругов 1–5, имеющие соседей, если пара не открывалась
(иначе следующая; пары, открытые до названия, — первые 7 строк `cel/vorota.csv`, только имена); контраст (а) — лучшая по K допущенная пара семейства W; контраст (б) — семейства V."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc2 as DOC2  # noqa: E402
import cel_doc3 as DOC3  # noqa: E402
import cel_doc4 as DOC4  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC5 = R.CEL.parent / "CEL_KRUG5.md"
VYVODY5 = R.CEL / "vyvody_krug5.md"
STORONA5 = R.CEL / "storona_krug5.json"
ROLE_MAIN, ROLE_A, ROLE_B = "главный (круги 1–5)", "контраст (а): смена стороны по состоянию рынка (W)", "контраст (б): двойной моментум с окном 63 (V)"
FAM_OF = {ROLE_A: "W", ROLE_B: "V"}


@functools.lru_cache(maxsize=None)
def has_nb(name):
    p = G.by_name().get(name)
    if p is not None:
        return bool(G.neighbours(p))
    return bool(G2.neighbours_names(name) or G3.neighbours_names(name) or G4.neighbours_names(name) or G5.neighbours_names(name))


def ranked(df, strat, where=None, need_nb=True):
    """Допущенные точки стратегии (круги 1–5) по K, затем проще (меньше условий), затем меньший номер; need_nb — только имеющие соседей."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    if need_nb:
        d = d[[has_nb(n) for n in d["name"]]]
    if where is not None:
        d = d[where.loc[d.index]]
    allp = G5.all_by_name5()
    return d.assign(kk=d["K"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def main_pair(df, opened):
    """Лучшая пара: сумма K по первым 10 × 10 точкам S3 и S4 с соседями; открывавшиеся ранее пары пропускаются."""
    a3, a4 = ranked(df, "S3"), ranked(df, "S4")
    cand = sorted(((x["K"] + y["K"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def best_pair(df, where):
    r = [ranked(df, s, where, need_nb=False) for s in ("S3", "S4")]
    return (r[0].iloc[0]["name"], r[1].iloc[0]["name"]) if all(len(x) for x in r) else None


def fam_mask(df, fam):
    return (df["krug"] == 5) & (df["fam"] == fam)


def named5(df, opened=()):
    """{роль: (S3, S4)}; контраст, совпавший с главным, не называется."""
    out = {}
    mp = main_pair(df, set(opened))
    if mp:
        out[ROLE_MAIN] = mp
    for role, fam in FAM_OF.items():
        p = best_pair(df, fam_mask(df, fam))
        if p and p != out.get(ROLE_MAIN):
            out[role] = p
    return out


def absent5(df, role):
    n = [int(((df["strat"] == s) & df["admitted"] & fam_mask(df, FAM_OF[role])).sum()) for s in ("S3", "S4")]
    return f"в семействе {FAM_OF[role]} нет допущенных точек (S3: {n[0]}, S4: {n[1]})" if min(n) == 0 else "пара совпала с главным"


def family_rows(df, fam):
    """Строки таблицы семейства: U — по базам: база без отбора, затем сетка (Lm, N) и узел (63; 4) круга 4; V, W, X, Y — пары «точка круга 4 (63; N) → точка семейства»."""
    rows = []

    def base_row(name):
        b = DOC4.row4(DOC2.get(df, name))
        return ["база: " + b[0]] + b[1:]

    if fam == "U":
        for spec in G5.BASES5:
            rows.append(base_row(G5.stem(spec)))
            rows += [DOC4.row4(DOC2.get(df, G4.m_name(spec, lm, n))) for lm in G5.LMS5 for n in G5.NS_U] + [DOC4.row4(DOC2.get(df, G4.m_name(spec, 63, 4)))]
        return rows
    last = None
    for _, r in df[fam_mask(df, fam)].iterrows():
        if r["base"] != last:
            rows.append(base_row(r["base"]))
            last = r["base"]
        rows.append(DOC4.row4(r))
    return rows


def side_tables(storona, df):
    """Только для W: доля сессий в медвежьем состоянии рынка по годам (флаг прошлого дня; в скобках — SMA ещё не определена) и вклад сторон (%/год, как столбец «дох.»)."""
    if not storona:
        return "(доли состояний и вклад сторон не посчитаны)"
    yrs = [str(y) for y in DOC.YEARS]
    bear = [[f"S = {s}"] + [f"{100 * v[y][0]:.0f} ({100 * v[y][1]:.0f})" if y in v else "—" for y in yrs] for s, v in storona["bear"].items()]
    sides = [[n, f"{float(DOC2.get(df, n)['ret']):.2f}", f"{s['ret_long']:.2f}", f"{s['ret_short']:.2f}", f"{s['expo_long']:.1f}", f"{s['expo_short']:.1f}"] for n, s in storona["sides"].items()]
    return "\n".join(["Доля сессий в медвежьем состоянии рынка, % (в скобках — флаг не определён: SMA ещё не набрана), по годам:", "", DOC.table(["SMA индекса"] + yrs, bear), "",
                      "Вклад сторон, %/год (определение столбца «дох.»; длинная + короткая = «дох.» с точностью до округления по бумагам) и экспозиция сторон, %:", "",
                      DOC.table(["точка", "дох. всего", "дох. длинная", "дох. короткая", "экспоз. длинная", "экспоз. короткая"], sides)])


RULES = [
    "- Рынок и движок — круга 4: дневные бары собраны из часовых (10…18), сигнал базы — `cel_strat2` (S3 H1 N50 M=N; S4 H4 p40 m3), веса 1/N: k = 17/N к позиции отобранной бумаги, "
    "сумма |весов| ≤ 1, плечо не используется (при N = 1 вес бумаги 1). Просадка в таблицах — по правилу карточки (среднее по 17 бумагам просадок единичной позиции); рядом справочно — просадка портфеля.",
    "- Отбор — в первую сессию месяца (Y — календарной недели с понедельником) по данным до предыдущей сессии включительно. U — N бумаг с наибольшей доходностью за Lm сессий (как M круга 4); Y — то же с Lm = 63 "
    "и недельным пересмотром (как Q).",
    "- V: N сильнейших за 63 сессии; бумага берётся, только если её доходность за La сессий выше накопленной за те же даты ключевой ставки (как N круга 4); не прошедшая не заменяется — её доля 1/N остаётся в деньгах.",
    "- W: флаг рынка — закрытие IMOEX прошлого завершённого дня против SMA S (S = 100 или 200 дней; флаг не определён, пока SMA не набрана, — вне рынка; IMOEX с 26.08.2014, SMA 200 — с 16.06.2015). "
    "Бычий: длинные по N сильнейшим за 63 сессии, сигнал базы как у M. Медвежий: короткие по N слабейшим за 63 сессии, по короткому сигналу той же базы с теми же параметрами "
    "(S3: закрытие ниже минимума N баров, выход — закрытие выше максимума M баров; S4: направление Supertrend вниз; машина состояний идёт непрерывно, флаг и отбор маскируют позицию). "
    "Состав сильнейших и слабейших пересматривается в первую сессию месяца; смена флага внутри месяца меняет сторону со следующего бара (флаг по прошлому дню, позиция бара t действует со следующего бара).",
    "- X: как W, но в медвежьем состоянии — вне рынка (коротких нет).",
    "- Перечень карточки — 62 точки (U 14, V 18, W 12, X 12, Y 6), итог карточки совпадает с перечнем. Точки круга 4 `…+lm63top2wNu`, `…+lm63top3wNu` — узлы U (в круг 5 не входят); `…+lm63top4wNu` — "
    "соседний узел по N (карточка называет его соседом в U; в перечень точек круга 5 не входит). Соседи для K: U — по Lm и N; V — по N и La; W, X — по N и S; Y — по N. «Выключено» соседом не считается.",
    "- База в таблицах: U — точка базы без отбора; V, W, X, Y — точка круга 4 `…+lm63top{N}wNu` той же базы и того же N. «Помогает» — мера ниже, чем у базы, у половины точек и больше.",
    "- Контраст (б) круга 4 (одно правило отбора у S3 и S4) в круге 5 не называется: карточка круга 5 называет контрасты (а) — W и (б) — V.",
]


def render(df, vyvody, storona, root=R.CEL, opened=()):
    d5 = df[df["krug"] == 5]
    mera = dict(zip(df["name"], df["mera"]))
    lag = {r["name"]: {k: r[k] for k, _ in DOC2.LAGS} for _, r in df.iterrows()}
    nm = named5(df, opened)
    out = ["# CEL_KRUG5 — круг 5, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек круга 5 — {len(d5)} (реестр `cel/reestr.csv`, номера "
           f"{int(d5['num'].min())}–{int(d5['num'].max())}), допущено {int(d5['admitted'].sum())}. Ворота этим кругом НЕ открывались. Шарп — избыточный, портфель с весами 1/N, ставка — "
           "фактическая ключевая. Проценты — доли цели, не bps. Точки — длинные (U, V, X, Y) и длинные с короткими (W), веса 1/N.", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    out += [DOC.table(["роль"] + DOC4.HEAD4, [[role] + DOC4.row4(DOC2.get(df, n)) for role, pair in nm.items() for n in pair]), ""]
    out += [f"- {role}: не назван — {absent5(df, role)}." for role in (ROLE_A, ROLE_B) if role not in nm]
    out += ["- Главный вариант — лучшая пара по сумме K среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–5, имеющих соседей; открывавшиеся ранее пары (первые 7 строк `cel/vorota.csv`, "
            "только имена пар на момент названия вариантов круга 5) пропускаются; при равенстве K — проще (меньше условий), затем меньший номер.", ""]
    for strat in ("S3", "S4"):
        top = ranked(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K допущенных точек среди кругов 1–5 (имеющих соседей)", "", DOC.table(DOC4.HEAD4, [DOC4.row4(r) for _, r in top.iterrows()]), ""]
    for fam, ru in G5.FAMILY_RU5.items():
        out += [f"## Семейство {fam}. {ru} ({int((d5['fam'] == fam).sum())} точек)", "", "Вывод по разработке: " + DOC3.verdict3(df, fam_mask(df, fam), mera, lag), "",
                DOC.table(DOC4.HEAD4, family_rows(df, fam)), ""]
        if fam == "W":
            out += [side_tables(storona, df), ""]
    names = sorted({n for pair in nm.values() for n in pair})
    yrs = [[n] + [f"{v:.3f}" for v in DOC.by_year(n, root)] for n in names]
    out += ["## Шарп по годам (close; названные точки; по сохранённым рядам)", "", DOC.table(["точка"] + [str(y) for y in DOC.YEARS] + ["2015–2021"], yrs), ""]
    out += ["## Правила и данные круга 5", "", *RULES, ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug5.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    vy = (root / "vyvody_krug5.md").read_text(encoding="utf-8") if (root / "vyvody_krug5.md").exists() else ""
    st = json.loads((root / "storona_krug5.json").read_text(encoding="utf-8")) if (root / "storona_krug5.json").exists() else {}
    return render(df, vy, st, root, V.opened_pairs(5) if opened is None else opened)
