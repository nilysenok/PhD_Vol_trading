"""Т-004, Л21: генерация CEL_KRUG3.md из реестра (круги 1–3), `cel/dannye_krug3.json` (сверка дневных баров из часовых) и ручного текста `cel/vyvody_krug3.md`.
Названные варианты по правилу карточки («Круг 3»): главный — лучшие по K допущенные точки S3 и S4 среди кругов 1–3, имеющие соседей, если пара не открывалась (иначе следующая);
контраст (а) — лучшая по K допущенная пара среди точек с короткой стороной (I, J+I); контраст (б) — лучшая по K допущенная пара семейства J без коротких."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc2 as DOC2  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC3 = R.CEL.parent / "CEL_KRUG3.md"
DANNYE3 = R.CEL / "dannye_krug3.json"
VYVODY3 = R.CEL / "vyvody_krug3.md"
ROLE_MAIN, ROLE_A, ROLE_B = "главный (круги 1–3)", "контраст (а): с короткой стороной (I, J+I)", "контраст (б): J без коротких"


@functools.lru_cache(maxsize=None)
def has_neighbours(name):
    p = G.by_name().get(name)
    if p is not None:
        return bool(G.neighbours(p))
    return bool(G2.neighbours_names(name) or G3.neighbours_names(name))


def ranked(df, strat, where=None, need_nb=True):
    """Допущенные точки стратегии (круги 1–3) по K, затем проще (меньше условий), затем меньший номер; need_nb — только имеющие соседей (главный вариант и «лучшие 15»);
    для контрастов (а), (б) карточка этого не требует (K без соседей равен собственной мере)."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    if need_nb:
        d = d[[has_neighbours(n) for n in d["name"]]]
    if where is not None:
        d = d[where.loc[d.index]]
    allp = G3.all_by_name3()
    return d.assign(kk=d["K"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def main_pair(df, opened):
    """Лучшая пара: сумма K по первым 10 × 10 точкам S3 и S4 с соседями; уже открывавшиеся пары пропускаются."""
    a3, a4 = ranked(df, "S3"), ranked(df, "S4")
    cand = sorted(((x["K"] + y["K"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def best_pair(df, where):
    r = [ranked(df, s, where, need_nb=False) for s in ("S3", "S4")]
    return (r[0].iloc[0]["name"], r[1].iloc[0]["name"]) if all(len(x) for x in r) else None


def named3(df, opened=()):
    """{роль: (S3, S4)}; контраст, совпавший с главным, не называется."""
    out = {}
    mp = main_pair(df, set(opened))
    if mp:
        out[ROLE_MAIN] = mp
    k3 = df["krug"] == 3
    pa = best_pair(df, k3 & (df["sides"] == "LS"))
    pb = best_pair(df, k3 & (df["fam"] == "J") & (df["sides"] == "L") & df["filt"].str.startswith("J") & ~df["filt"].str.startswith("JI"))
    for role, p in ((ROLE_A, pa), (ROLE_B, pb)):
        if p and p != out.get(ROLE_MAIN):
            out[role] = p
    return out


def absent3(df, role):
    k3 = df["krug"] == 3
    where = k3 & (df["sides"] == "LS") if role == ROLE_A else k3 & (df["fam"] == "J") & (df["sides"] == "L") & df["filt"].str.startswith("J") & ~df["filt"].str.startswith("JI")
    n = [int(((df["strat"] == s) & df["admitted"] & where).sum()) for s in ("S3", "S4")]
    return f"в семействе нет допущенных точек (S3: {n[0]}, S4: {n[1]})" if min(n) == 0 else "пара совпала с главным"


def groups(fam):
    if fam == "J":
        return {"J (только длинные)": lambda d: d["filt"].str.startswith("J") & ~d["filt"].str.startswith("JI"), "J+I (длинные по моментуму, короткие при медвежьем рынке)": lambda d: d["filt"].str.startswith("JI")}
    if fam == "L":
        return {"дневные на барах из часовых": lambda d: d["name"].str.contains("-Dh-") & ~d["name"].str.contains("top"),
                "отбор N сильнейших, веса 1/N, просадка единичной позиции": lambda d: d["name"].str.contains("top")}
    return {fam: lambda d: d["fam"] == fam}


def verdict3(df, sel, mera, lag):
    """Вывод по группе точек круга 3 по разработке: у скольких мера ниже, чем у базы; средняя разность отставаний, п.п.; допущено."""
    d = df[sel]
    rows = [(r["name"], r["base"]) for _, r in d.iterrows() if isinstance(r["base"], str) and r["base"] in mera]
    if not rows:
        return "базы для сравнения нет."
    dm = np.array([mera[n] - mera[b] for n, b in rows])
    better = int((dm < -1e-9).sum())
    chg = {ru: float(np.mean([lag[n][k] - lag[b][k] for n, b in rows])) for k, ru in DOC2.LAGS}
    bi = int(np.argmin(dm))
    word = "помогает" if better / len(rows) >= 0.5 else "нет"
    return (f"**{word}**: мера ниже, чем у базы, у {better} из {len(rows)} точек (правило: «помогает» — у половины и больше); допущено {int(d['admitted'].sum())} из {len(d)}; "
            "средняя разность отставаний от базы — " + ", ".join(f"{ru} {100 * v:+.1f} п.п." for ru, v in chg.items())
            + f"; наибольшее снижение меры — {rows[bi][0]} ({100 * mera[rows[bi][0]]:.1f} % против {100 * mera[rows[bi][1]]:.1f} % у базы {rows[bi][1]}).")


def family_table(df, fam):
    d = df[(df["krug"] == 3) & (df["fam"] == fam)]
    names = set(df["name"])
    rows, seen = [], set()
    for bn, g in d.groupby("base", sort=False):
        if bn in names and bn not in seen:
            seen.add(bn)
            x = DOC2.row2(DOC2.get(df, bn))
            rows.append(["база: " + x[0]] + x[1:])
        rows += [DOC2.row2(r) for _, r in g.iterrows()]
    return DOC.table(DOC2.HEAD2, rows)


RULES = [
    "- Дневные бары круга 3 — из часовых (10…18): open первого, high / low, close последнего часового бара дня, объём — сумма. Они же — SMA-фильтры «своего тренда», отбор N сильнейших "
    "(126 сессий), уровни дней (F) и календарь месяцев; имена таких точек — `Dh`, точки круга 1 (дневной файл) не затронуты.",
    "- I: длинные без фильтра; короткая разрешена, только когда закрытие IMOEX прошлого завершённого дня ниже SMA 200 (Ib), либо индекс и бумага ниже своих SMA 200 (Ibb); флаг — по "
    "прошлому завершённому дню на любом таймфрейме (у дневных баров тоже, в отличие от фильтров круга 1). Фильтр — маска на сигнал «короткая» базы; SMA не определена — не медвежий.",
    "- J: длинная разрешена, только если доходность бумаги C[i]/C[i−L] − 1 за L {126, 252} сессий (i — последняя завершённая сессия строго раньше дня бара) выше накопленной за те же "
    "даты ключевой ставки Π(1 + ставка/365) − 1 по календарным дням (ставка на день — действовавшая, ряд `key_rate_cbr`, без заглядывания). J+I: то же плюс короткая, если индекс ниже SMA 200 "
    "(Ib) и доходность окна ниже нуля. Нет L сессий истории — позиции нет.",
    "- Веса 1/N (L): k = 17/N к позиции отобранной бумаги в «среднем по 17»; просадка — среднее по 17 бумагам просадок ЕДИНИЧНОЙ позиции (позиция 0/1 как при весах 1/17; сумма доходностей "
    "бумаги, делённая на k), остальные показатели — с весами. Имена `…+top{N}wNu`; точки круга 2 `…+top{N}wN` (старая просадка вклада) в реестре остаются как есть.",
    "- Перечень карточки — 107 точек (I 24, J 24, J+I 16, K 21, L 22); `S3-H1-N100-MN-L-f0+prof252h` совпадает по определению с точкой круга 2 `…+prof252` и пересчитана на барах из часовых "
    "(перечень требует 3 точки); `S4-H4-p40-m3-L-f0+prof252` (круг 2) в круг 3 не входит — карточка считает 3 новых.",
    "- Соседи для K: I — по N базы (у S4 — по m дневных баз; у баз H4, H1 соседей нет); J, J+I — по L и по N базы (у S4 — по m дневных баз); K — по T, W, N, (p, m); L — по N, по m, по N отбора. "
    "«Выключено» соседом не считается (в карточке не названо). Точки без соседей — K равен их мере и в «лучшие с плато» и в главный вариант не идут.",
]


def render(df, dannye, vyvody, root=R.CEL, opened=()):
    d3 = df[df["krug"] == 3]
    mera = dict(zip(df["name"], df["mera"]))
    lag = {r["name"]: {k: r[k] for k, _ in DOC2.LAGS} for _, r in df.iterrows()}
    nm = named3(df, opened)
    out = ["# CEL_KRUG3 — круг 3, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек круга 3 — {len(d3)} (реестр `cel/reestr.csv`, номера "
           f"{int(d3['num'].min())}–{int(d3['num'].max())}), допущено {int(d3['admitted'].sum())}. Ворота этим кругом НЕ открывались. Шарп — избыточный, портфель 1/17 "
           "(для весов 1/N — по портфелю с этими весами), ставка — фактическая ключевая. Проценты — доли цели, не bps.", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    out += [DOC.table(["роль"] + DOC2.HEAD2, [[role] + DOC2.row2(DOC2.get(df, n)) for role, pair in nm.items() for n in pair]), ""]
    out += [f"- {role}: не назван — {absent3(df, role)}." for role in (ROLE_A, ROLE_B) if role not in nm]
    out += ["- Главный вариант — лучшая пара по сумме K среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–3, имеющих соседей; пары, уже открывавшиеся (`cel/vorota.csv`, имена пар), "
            "пропускаются; при равенстве K — проще (меньше условий), затем меньший номер.", ""]
    for strat in ("S3", "S4"):
        top = ranked(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K допущенных точек среди кругов 1–3 (имеющих соседей)", "", DOC.table(DOC2.HEAD2, [DOC2.row2(r) for _, r in top.iterrows()]), ""]
    for fam, ru in G3.FAMILY_RU3.items():
        out += [f"## Семейство {fam}. {ru} ({int((d3['fam'] == fam).sum())} точек)", ""]
        out += [f"Вывод по разработке — {g}: " + verdict3(df, (df["krug"] == 3) & (df["fam"] == fam) & f(df), mera, lag) for g, f in groups(fam).items()]
        out += ["", family_table(df, fam), ""]
    names = sorted({n for pair in nm.values() for n in pair})
    yrs = [[n] + [f"{v:.3f}" for v in DOC.by_year(n, root)] for n in names]
    out += ["## Шарп по годам (close; названные точки; по сохранённым рядам)", "", DOC.table(["точка"] + [str(y) for y in DOC.YEARS] + ["2015–2021"], yrs), ""]
    out += ["## Данные и правила круга 3", "", data_text(dannye), "", *RULES, ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug3.md`, ещё не написан)", ""]
    return "\n".join(out)


def data_text(c):
    yr = "; ".join(f"{y}: {100 * v['close_same']:.0f} % / {100 * v['open_same']:.0f} %" for y, v in c["by_year"].items())
    return (f"- Дневные бары из часовых: {c['days_h']} (бумага, день) против {c['days_d']} в дневном файле; общих {c['both']}; только в часовых {c['only_hourly']}, только в дневном {c['only_daily']}. "
            f"Закрытия совпадают в {100 * c['close_same']:.2f} % общих дней (99-й процентиль относительного расхождения {100 * c['close_rel_p99']:.3f} %), открытия — в {100 * c['open_same']:.2f} %. "
            f"Доля совпадений закрытие / открытие по годам: {yr}. Закрытия до июня 2020 совпадают; расхождение с 22.06.2020 — вечерняя сессия в дневном файле (часовой ряд кончается баром 18:00); "
            "открытия дневного файла отличаются от открытия первого часового бара с 2015 года (причина не разбиралась); круг 3 берёт цены только из часовых баров.")


def opened_pairs():
    """Имена уже открывавшихся пар (`cel/vorota.csv`): только пары (s3, s4), чтобы пропустить их при выборе; значения открытий не читаются."""
    return [(r["s3"], r["s4"]) for r in V.read_rows(V.VOROTA)]


def build(df, root=R.CEL, opened=None):
    dannye = json.loads((root / "dannye_krug3.json").read_text(encoding="utf-8"))
    vy = (root / "vyvody_krug3.md").read_text(encoding="utf-8") if (root / "vyvody_krug3.md").exists() else ""
    return render(df, dannye, vy, root, opened_pairs() if opened is None else opened)
