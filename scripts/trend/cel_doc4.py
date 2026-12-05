"""Т-004, Л22: генерация CEL_KRUG4.md из реестра (круги 1–4), ручного текста `cel/vyvody_krug4.md` и `cel/vybor_krug4.json` (доли периодов отбора по бумагам для названных точек).
Названные варианты по правилу карточки («Круг 4»): главный — лучшие по K допущенные точки S3 и S4 среди кругов 1–4, имеющие соседей, если пара не открывалась (иначе следующая);
контраст (а) — лучшая по K допущенная пара семейства N (двойной моментум); контраст (б) — лучшая по сумме K пара точек круга 4, у которых у S3 и S4 одно и то же правило отбора
(семейство, Lm, N, период пересмотра совпадают)."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc2 as DOC2  # noqa: E402
import cel_doc3 as DOC3  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC4 = R.CEL.parent / "CEL_KRUG4.md"
VYVODY4 = R.CEL / "vyvody_krug4.md"
VYBOR4 = R.CEL / "vybor_krug4.json"
ROLE_MAIN, ROLE_A, ROLE_B = "главный (круги 1–4)", "контраст (а): двойной моментум (N)", "контраст (б): одно правило отбора у S3 и S4"
HEAD4 = DOC2.HEAD2[:8] + ["просадка портфеля %"] + DOC2.HEAD2[8:]


def row4(r):
    """Строка таблицы: как у круга 2–3, плюс просадка портфеля (справочно; пусто — веса 1/17)."""
    x = DOC2.row2(r)
    dp = r.get("dd_port")
    return x[:8] + ["—" if dp is None or pd.isna(dp) else f"{dp:.1f}"] + x[8:]


@functools.lru_cache(maxsize=None)
def has_nb(name):
    p = G.by_name().get(name)
    if p is not None:
        return bool(G.neighbours(p))
    return bool(G2.neighbours_names(name) or G3.neighbours_names(name) or G4.neighbours_names(name))


def ranked(df, strat, where=None, need_nb=True):
    """Допущенные точки стратегии (круги 1–4) по K, затем проще (меньше условий), затем меньший номер; need_nb — только имеющие соседей."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    if need_nb:
        d = d[[has_nb(n) for n in d["name"]]]
    if where is not None:
        d = d[where.loc[d.index]]
    allp = G4.all_by_name4()
    return d.assign(kk=d["K"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def main_pair(df, opened):
    """Лучшая пара: сумма K по первым 10 × 10 точкам S3 и S4 с соседями; уже открывавшиеся пары пропускаются."""
    a3, a4 = ranked(df, "S3"), ranked(df, "S4")
    cand = sorted(((x["K"] + y["K"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def rule_key(name):
    """Правило отбора точки круга 4: (семейство, Lm, N, период пересмотра); у точек других кругов — None."""
    p = G4.all_by_name4()[name]
    return (p.sel, p.lm, p.o("top"), p.per) if isinstance(p, G4.P4) else None


def pair_same_rule(df):
    """Лучшая по сумме K пара допущенных точек круга 4 с одним правилом отбора у S3 и S4 (при равенстве — проще, затем меньшие номера)."""
    d = df[(df["krug"] == 4) & df["admitted"]]
    allp = G4.all_by_name4()
    cand = []
    for _, x in d[d["strat"] == "S3"].iterrows():
        for _, y in d[d["strat"] == "S4"].iterrows():
            if rule_key(x["name"]) == rule_key(y["name"]):
                cand.append((round(x["K"] + y["K"], 9), allp[x["name"]].complexity() + allp[y["name"]].complexity(), x["num"], y["num"], x["name"], y["name"]))
    return min(cand)[4:] if cand else None


def best_pair(df, where):
    r = [ranked(df, s, where, need_nb=False) for s in ("S3", "S4")]
    return (r[0].iloc[0]["name"], r[1].iloc[0]["name"]) if all(len(x) for x in r) else None


def named4(df, opened=()):
    """{роль: (S3, S4)}; контраст, совпавший с главным, не называется."""
    out = {}
    mp = main_pair(df, set(opened))
    if mp:
        out[ROLE_MAIN] = mp
    for role, p in ((ROLE_A, best_pair(df, (df["krug"] == 4) & (df["fam"] == "N"))), (ROLE_B, pair_same_rule(df))):
        if p and p != out.get(ROLE_MAIN):
            out[role] = p
    return out


def absent4(df, role):
    if role == ROLE_A:
        n = [int(((df["strat"] == s) & df["admitted"] & (df["krug"] == 4) & (df["fam"] == "N")).sum()) for s in ("S3", "S4")]
        return f"в семействе N нет допущенных точек (S3: {n[0]}, S4: {n[1]})" if min(n) == 0 else "пара совпала с главным"
    return "нет допущенной пары S3 и S4 с одним правилом отбора" if pair_same_rule(df) is None else "пара совпала с главным"


def family_rows(df, fam):
    """Строки таблицы семейства: M — по базам: база без отбора, затем сетка (Lm, N) (точки круга 3 — как есть); N, O, P, Q — пары «M (126; N) → точка семейства»."""
    rows = []

    def base_row(name):
        b = row4(DOC2.get(df, name))
        return ["база: " + b[0]] + b[1:]

    for spec in G4.BASES:
        if fam == "M":
            rows.append(base_row(G4.stem(*spec)))
            rows += [row4(DOC2.get(df, G4.m_name(spec, lm, n))) for lm in G4.LMS for n in G4.NS_M]
        else:
            for n in G4.NS[fam]:
                rows += [base_row(G4.m_name(spec, 126, n)), row4(DOC2.get(df, f"{G4.stem(*spec)}+" + G4.TAG[fam].format(n=n)))]
    return rows


def m_names():
    return {G4.m_name(s, lm, n) for s in G4.BASES for lm in G4.LMS for n in G4.NS_M}


def m_marginals(df):
    """Медианы по сетке M (точки круга 4 и узлы круга 3): по Lm и по N — Шарп, мера, допущено."""
    allp = G4.all_by_name4()
    d = df[df["name"].isin(m_names())].copy()
    d["lm"] = [getattr(allp[n], "lm", 126) for n in d["name"]]                       # узлы круга 3 — (126; N)
    d["n"] = [allp[n].o("top") for n in d["name"]]
    lines = []
    for strat in ("S3", "S4"):
        for col, ru in (("lm", "окно Lm"), ("n", "число бумаг N")):
            g = d[d["strat"] == strat].groupby(col)
            lines.append(f"- {strat}, {ru}: " + "; ".join(f"{k} — Шарп (медиана) {x['sharpe'].median():.3f}, мера {DOC.pct(x['mera'].median())} %, допущено {int(x['admitted'].sum())} из {len(x)}"
                                                             for k, x in g))
    return "\n".join(lines)


RULES = [
    "- Рынок и движок — круга 3: дневные бары собраны из часовых (10…18; `CEL_KRUG3.md`, «Данные»), база сигнала — без изменений (`cel_strat2`, фильтр SMA 200 у `own`); отбор бумаг "
    "меняет только маску позиции бумаги в периоде, веса 1/N: k = 17/N к позиции отобранной бумаги, сумма весов ≤ 1, плечо не используется. Просадка в таблицах — по правилу карточки "
    "(среднее по 17 бумагам просадок единичной позиции); рядом справочно — просадка портфеля: наибольшее падение накопленной суммы дневных доходностей портфеля с этими весами "
    "(после комиссии) от прежнего максимума, формула та же, что у просадки бумаги.",
    "- Отбор считается в первую сессию периода (месяц — M, N, O, P; календарная неделя с понедельником — Q) по данным до предыдущей сессии включительно; бары периода его не видят. "
    "Период без отбора (нет ни одной бумаги с историей) — вне рынка.",
    "- M, Q: N бумаг с наибольшей доходностью за Lm сессий; нет Lm + 1 закрытий — бумага не участвует (при Lm = 252 первые месяцы 2015 года, пока нет 253 закрытий с июня 2014, — вне рынка; "
    "при Lm = 126 — с декабря 2014). Равенство — по порядку списка бумаг.",
    "- N: те же N сильнейших за 126 сессий, но бумага берётся, только если её доходность за 252 сессии (C[i]/C[i−252] − 1, i — прошлая сессия) выше накопленной за те же даты ключевой "
    "ставки (как J круга 3); не прошедшая бумага не заменяется следующей по рангу — её доля 1/N остаётся в деньгах; нет 252 сессий истории — не прошла (начало 2015 года — вне рынка).",
    "- O: N бумаг с наибольшей суммой дневных доходностей самой стратегии после комиссии за 252 сессии до прошлой сессии (состояние бумаги до отбора, с её фильтром); история короче "
    "окна — окно усекается; равенство (в том числе нулевые суммы бумаг, не бывших в рынке) — по порядку списка бумаг, нулевая и отрицательная сумма бумагу не исключают.",
    "- P: N сильнейших за 126 сессий; торгуются только «прибыльные на окне 252» (сумма доходностей стратегии по бумаге после комиссии > 0); доля непрошедших остаётся в деньгах.",
    "- Перечень карточки — 102 точки (M 52, N 15, O 15, P 10, Q 10), итог карточки совпадает с перечнем. Точки круга 3 (126; 4) и (126; 6) четырёх баз в круг 4 не входят и в реестре "
    "остаются как есть; они — соседи в семействе M. Соседи для K: M — по Lm и N; N, O — по N {3, 4, 6}; P, Q — по N {4, 6}. «Выключено» соседом не считается.",
    "- База в таблицах: M — точка базы без отбора; N, O, P, Q — точка M (126; N) той же базы и того же N. «Помогает» — мера ниже, чем у базы, у половины точек и больше.",
    "- Реестр: новый столбец `dd_port` (просадка портфеля, %, только для весов 1/N кругов 3–4; прежние столбцы и строки 1–548 не менялись, поле у них пустое, кроме 12 точек круга 3 "
    "с весами 1/N: их `dd_port` пересчитан, прежние показатели воспроизведены).",
    "- Контраст (б): лучшая по сумме K пара среди точек круга 4, у которых у S3 и S4 одно и то же правило отбора (семейство, Lm, N, период пересмотра); точки круга 3 в этот перебор не входят.",
]


def shares_table(vybor, names):
    cols = [n for n in names if n in vybor]
    if not cols:
        return "(доли отбора не посчитаны)"
    rows = [[t] + [f"{100 * vybor[n]['share'].get(t, 0.0):.0f}" for n in cols] for t in D.TICKERS]
    head = ["бумага"] + [f"{n} ({vybor[n]['periods']} {'нед.' if vybor[n]['per'] == 'W' else 'мес.'})" for n in cols]
    miss = [n for n in names if n not in vybor]
    note = ("\n\nБез отбора бумаг (отбор — только у точек кругов 2–4 с N сильнейших): " + ", ".join(miss) + ".") if miss else ""
    return DOC.table(head, rows) + note


def render(df, vyvody, vybor, root=R.CEL, opened=()):
    d4 = df[df["krug"] == 4]
    mera = dict(zip(df["name"], df["mera"]))
    lag = {r["name"]: {k: r[k] for k, _ in DOC2.LAGS} for _, r in df.iterrows()}
    nm = named4(df, opened)
    out = ["# CEL_KRUG4 — круг 4, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек круга 4 — {len(d4)} (реестр `cel/reestr.csv`, номера "
           f"{int(d4['num'].min())}–{int(d4['num'].max())}), допущено {int(d4['admitted'].sum())}. Ворота этим кругом НЕ открывались. Шарп — избыточный, портфель с весами 1/N, ставка — "
           "фактическая ключевая. Проценты — доли цели, не bps. Все точки — только длинные, веса 1/N.", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    out += [DOC.table(["роль"] + HEAD4, [[role] + row4(DOC2.get(df, n)) for role, pair in nm.items() for n in pair]), ""]
    out += [f"- {role}: не назван — {absent4(df, role)}." for role in (ROLE_A, ROLE_B) if role not in nm]
    out += ["- Главный вариант — лучшая пара по сумме K среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–4, имеющих соседей; открывавшиеся ранее пары (`cel/vorota.csv`, "
            "только имена пар на момент названия вариантов круга) пропускаются; при равенстве K — проще (меньше условий), затем меньший номер.", ""]
    for strat in ("S3", "S4"):
        top = ranked(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K допущенных точек среди кругов 1–4 (имеющих соседей)", "", DOC.table(HEAD4, [row4(r) for _, r in top.iterrows()]), ""]
    for fam, ru in G4.FAMILY_RU4.items():
        out += [f"## Семейство {fam}. {ru} ({int((d4['fam'] == fam).sum())} точек)", "",
                "Вывод по разработке: " + DOC3.verdict3(df, (df["krug"] == 4) & (df["fam"] == fam), mera, lag), ""]
        if fam == "M":
            out += [m_marginals(df), ""]
        out += [DOC.table(HEAD4, family_rows(df, fam)), ""]
    names = sorted({n for pair in nm.values() for n in pair})
    yrs = [[n] + [f"{v:.3f}" for v in DOC.by_year(n, root)] for n in names]
    out += ["## Шарп по годам (close; названные точки; по сохранённым рядам)", "", DOC.table(["точка"] + [str(y) for y in DOC.YEARS] + ["2015–2021"], yrs), ""]
    out += ["## Какие бумаги отбирались: доля периодов отбора, % (названные точки; окно оценки 2015–2021)", "", shares_table(vybor, names), ""]
    out += ["## Правила и данные круга 4", "", *RULES, ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug4.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    vy = (root / "vyvody_krug4.md").read_text(encoding="utf-8") if (root / "vyvody_krug4.md").exists() else ""
    vb = json.loads((root / "vybor_krug4.json").read_text(encoding="utf-8")) if (root / "vybor_krug4.json").exists() else {}
    return render(df, vy, vb, root, V.opened_pairs(4) if opened is None else opened)
