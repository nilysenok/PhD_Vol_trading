"""Т-005, Л32: генерация CEL_KRUG10.md из реестра (круги 1–10, столбцы `ret_k`, `tpy_k`, `mera_k`, `K_k`), ручного текста `cel/vyvody_krug10.md` и сохранённых рядов названных точек. Кандидаты круга — по
порядку карточки («Т-005 — новый порядок ворот», «Круг 10»): (1) главный — лучшая по сумме K_k пара среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–10, имеющих соседей; (2) по паре на семейство
DA, DB, DC — лучшая по K_k допущенная точка S3 и лучшая S4 семейства (соседи не нужны: у правил без числового параметра K_k = мера точки, названо до счёта; если в семействе точки одной стратегии — вторая
из главного варианта); (3) семейство DE — каждая допущенная точка S4 перечня с каждым из двух правил в паре с S3 лучшей пары всех открытий (`cel_grid10.S3_PAIR`). Совпавшие с названными выше и открытые
пары пропускаются. Открытые пары — первые 29 строк `cel/vorota.csv` (`OPENED_BEFORE[10]`): новые открытия документ не меняют."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc9 as DOC9  # noqa: E402
import cel_doc10b as D10  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC10 = R.CEL.parent / "CEL_KRUG10.md"
ROLE_MAIN = "главный (круги 1–10)"
FAMS = ("DA", "DB", "DC")


def opened10(path=V.VOROTA):
    """Открытые пары на момент названия кандидатов круга 10: первые 29 строк `vorota.csv` (только имена)."""
    return V.opened_pairs(10, path)


def has_nb(name, krug):
    """Есть соседи для K: у точки круга 10 — по решётке круга 10, у точек кругов 1–9 — как при их счёте (круг 9 после круга 10 соседей не получает)."""
    return bool(G10.neighbours_names(name)) if krug == 10 else DOC9.has_nb(name)


def _order(d):
    allp = G10.all_by_name10()
    return d.assign(kk=d["K_k"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def ranked(df, strat):
    """Допущенные точки стратегии (круги 1–10), имеющие соседей, по K_k, затем проще (меньше условий), затем меньший номер."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    return _order(d[[has_nb(n, int(k)) for n, k in zip(d["name"], d["krug"])]])


def main_pair(df, opened):
    """Лучшая пара: сумма K_k по первым 10 × 10 точкам S3 и S4 с соседями; открывавшиеся ранее пары пропускаются."""
    a3, a4 = ranked(df, "S3"), ranked(df, "S4")
    cand = sorted(((x["K_k"] + y["K_k"], i, j, x["name"], y["name"]) for i, (_, x) in enumerate(a3.head(10).iterrows()) for j, (_, y) in enumerate(a4.head(10).iterrows())))
    return next(((c[3], c[4]) for c in cand if (c[3], c[4]) not in opened), None)


def fam_best(df, fam, strat):
    """Лучшая по K_k допущенная точка круга 10 семейства fam для стратегии (при равенстве — проще, затем меньший номер); нет такой — None."""
    d = df[(df["strat"] == strat) & df["admitted"] & (df["fam"] == fam) & (df["krug"] == 10)]
    return _order(d).iloc[0]["name"] if len(d) else None


def select10(df, opened):
    """({роль: (S3, S4)}, {семейство: пояснение, почему пары нет}, [DE: {s4, status}]); главный вариант — первым, затем DA, DB, DC, затем пары DE."""
    out, notes, op = {}, {}, set(map(tuple, opened))
    mp = main_pair(df, op)
    if mp:
        out[ROLE_MAIN] = mp
    for fam in FAMS:
        s3, s4 = fam_best(df, fam, "S3"), fam_best(df, fam, "S4")
        if not (s3 or s4):
            notes[fam] = "допущенных точек в семействе нет"
        elif not mp:
            notes[fam] = "главный вариант не назван — вторую точку пары взять не из чего"
        else:
            pair = (s3 or mp[0], s4 or mp[1])
            if pair == mp or pair in op or pair in out.values():
                notes[fam] = f"пара {pair[0]} + {pair[1]} совпала с главным, с ранее названной или уже открывалась — пропущена"
            else:
                out[f"семейство {fam}: {G10.FAMILY_RU10[fam]}"] = pair
                notes[fam] = ""
    by, de = df.set_index("name", drop=False), []
    for s4 in G10.DE_S4:
        for rule in G10.RULES:
            n, pair = f"{s4}+{rule}", (G10.S3_PAIR, f"{s4}+{rule}")
            if not by.loc[G10.S3_PAIR, "admitted"]:
                st = "S3 партнёра нет среди допущенных"
            elif not by.loc[n, "admitted"]:
                st = "не допущена"
            elif pair in op:
                st = "пара уже открыта"
            elif pair in out.values():
                st = "совпала с названной выше"
            else:
                st = "кандидат"
                out[f"семейство DE: {n}"] = pair
            de.append({"s4": n, "status": st})
    return out, notes, de


RULES10 = [
    "- Движок — круга 9 (`cel_run9.Bundle`, `cel_run8.wides8`): дневные бары из часовых (10…18), без фильтра; веса — доли 1/N (позиция = состояние × 17/N; без отбора — единичные); плечо не используется. "
    "Дивидендное правило навешивается на точку-основу кругов 4–8 общим способом (`cel_grid10.div_point`): состояние основы (канал, полоса, отбор, фильтры) считается её же движком на рынке правила, правила не копируются.",
    "- `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 зачисляется держателю на закрытии последнего дня с дивидендом (T+2 по барам; с 31.07.2023 T+1 — на разработке не встречается); свод "
    "`div_sverka_svod.csv`, строки с реестром ≤ 30.12.2021 и `godna_korr` = 1; единицы VTBR приведены (множитель 5000 для выплат до 15.07.2024, проверка правдоподобия при загрузке — `cel/div_vtbr_popravka.md`). "
    "`exd`: сигнал и отбор — на прямо скорректированном ряду (цены с дня отсечки делятся на (1 − D/закрытие накануне), прошлое не меняется — заглядывания за день отсечки нет); позиция закрывается на закрытии последнего "
    "дня с дивидендом и может открыться вновь по сигналу не раньше закрытия дня отсечки; дивиденд не получается. Коротких позиций у основ DA–DC нет; у `sw200` (DE) короткая сторона есть — она платит дивиденд (`dv`) "
    "и закрывается перед отсечкой (`exd`).",
    "- Точки с † — точки круга 9, посчитанные ДО исправления единиц VTBR (П18): значения из реестра как есть (у части занижены; поправка — `cel/div_vtbr_popravka.md`); в круге 10 они стоят узлами решёток и "
    "в таблицах рядом с новыми. В кандидаты семейств идут только новые точки круга 10; в главный вариант и в списки 15 лучших — точки кругов 1–10.",
    "- Основа без дивидендов, которой нет в реестре, посчитана как точка кругов 4–8 (`cel_grid10`, строка реестра круга 10, семейство прежнего круга 8): иначе рядом с точкой с дивидендами нечего показать; "
    "в кандидаты она не идёт (соседей нет).",
    "- Столбцы таблиц: доходность и сделки — календарная шкала («в год» = сумма / 7 лет, `ret_k`, `tpy_k`); «приб. дней %» — `wr_t`; отставание по доходности — по `ret_k`; `мера_k` — наибольшее из четырёх "
    "отставаний; `K_k` — среднее `мера_k` по точке и её соседям решётки (DA: шаг по числу бумаг внутри основы, отбора и правила; DB `atr…`: шаг по N; DC: `lm126` N 2 — 3, у `lm63top1` сосед — `lm63top2` "
    "с тем же правилом; у остальных `K_k` = мера точки, названо до счёта); просадка — по правилу карточки (среднее по 17 бумагам просадок единичной позиции), рядом просадка портфеля. Шарп — избыточный, "
    "ставка — фактическая ключевая, √252.",
    "- Названные варианты: правило карточки («Круг 10»); открытые пары (29 строк `cel/vorota.csv`) пропускаются; при равенстве `K_k` — проще (меньше условий), затем меньший номер. "
    "Ворота этим кругом НЕ открывались; бары позже 30.12.2021 и строки свода с реестром позже 30.12.2021 не читались. Ряды названных точек (кроме точек круга 9) и их основ без дивидендов — "
    "`docs/plany/trend/cel/<имя>/daily.parquet`.",
]


def head_text(df):
    d10 = df[df["krug"] == 10]
    div = d10[d10["fam"].isin(G10.FAMILY_RU10)]
    fam = {f: int((div["fam"] == f).sum()) for f in G10.FAMILY_RU10}
    nodes = {f: len(G10.family_nodes(f)) for f in G10.FAMILY_RU10}
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 10 в реестре — {len(d10)} (номера {int(d10['num'].min())}–{int(d10['num'].max())}): "
            f"точек с дивидендами {len(div)} (DA {fam['DA']}, DB {fam['DB']}, DC {fam['DC']}, DE {fam['DE']}) и основ без дивидендов {len(d10) - len(div)}; допущено новых точек с дивидендами "
            f"{int(div['admitted'].sum())}. Сочетаний по перечню: DA {nodes['DA']}, DB {nodes['DB']}, DC {nodes['DC']}, DE {nodes['DE']} = {sum(nodes.values())} (итог карточки 156 — расхождения нет); "
            f"{sum(nodes.values()) - len(div)} из них уже посчитаны в круге 9 (†) и в круг не входят. Ворота этим кругом НЕ открывались. Показатели точек с дивидендами посчитаны с дивидендами; рядом в таблицах — "
            "та же точка без дивидендов. Шарп — избыточный, веса 1/N (без отбора — 1/17), ставка — фактическая ключевая; доходность и сделки в год — на календарной шкале; мера и K — `mera_k`, `K_k`. "
            "Все числа — разработка: подбор основ и счёт идут на одних данных, это потолок, честной половины нет (половины 2015–2018 и 2019–2021 приведены справочно).")


def names_and_bases(nm, de, df):
    """Имена названных точек и их основы (для рядов и таблицы «Шарп по годам»)."""
    by = df.set_index("name", drop=False)
    named = sorted({n for pair in nm.values() for n in pair})
    return named, sorted({by.loc[n, "base"] for n in named if n in by.index and by.loc[n, "base"] in by.index and by.loc[n, "base"] != n} - set(named))


def year_cells(name, root):
    """Шарп по годам 2015–2021 и за окно по сохранённому ряду; нет ряда — прочерки."""
    if not (root / name / "daily.parquet").exists():
        return ["—"] * (len(DOC.YEARS) + 1)
    return [f"{v:.3f}" for v in DOC.by_year(name, root)]


def render(df, vyvody, root=R.CEL, opened=()):
    nm, notes, de = select10(df, opened)
    by = df.set_index("name", drop=False)
    d10 = df[df["krug"] == 10]
    allnodes = list(dict.fromkeys(n for f in G10.FAMILY_RU10 for n in G10.family_nodes(f)))       # узел, стоящий в двух семействах (DE и DA, DB, DC), считается один раз
    out = ["# CEL_KRUG10 — круг 10, разработка 2015–2021 (Т-005; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df), "",
           "## Кандидаты круга по новому порядку (только по разработке)", ""]
    out += [DOC.table(["роль"] + D10.HEAD10, [[role] + D10.row10(by.loc[n]) for role, pair in nm.items() if not role.startswith("семейство DE") for n in pair]), ""]
    out += [f"- Семейство {fam}: пары нет — {why}." for fam, why in notes.items() if why]
    out += ["- Главный вариант — лучшая пара по сумме K_k среди первых 10 допущенных точек S3 и 10 точек S4 кругов 1–10, имеющих соседей; пары по семействам DA, DB, DC — лучшая по K_k допущенная точка S3 и "
            "лучшая S4 семейства (если у семейства точки одной стратегии — вторая из главного варианта); семейство DE — ниже.", "",
            "Уже открытые пары (к моменту названия): " + "; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) + ".", "",
            f"## Семейство DE: пары с S3 `{G10.S3_PAIR}`", "", "Каждая точка S4 перечня DE с каждым из двух правил; S3 — лучшая пара всех открытий (открытие 29). Недопущенные — с причиной в столбце «допуск».", "",
            D10.de_table(df, de), "", "S3 партнёр:", "", DOC.table(D10.HEAD10, [D10.row10(by.loc[G10.S3_PAIR])]), ""]
    for strat in ("S3", "S4"):
        top = ranked(df, strat).head(15)
        out += [f"## {strat}: 15 лучших по K_k допущенных точек среди кругов 1–10 (имеющих соседей)", "", DOC.table(D10.HEAD10, [D10.row10(r) for _, r in top.iterrows()]), ""]
    out += ["## Сводка по семействам", "", D10.summary_table(df), "", "Вклад дивидендов по стратегиям и правилам (все узлы перечня, Δ = с дивидендами − основа без них):", "", D10.rule_summary(df, allnodes), "",
            "`dv` против `exd` на одной основе (все основы перечня, у которых есть оба правила):", ""]
    out += [f"- {x}" for x in D10.head_to_head_text(df, allnodes)] + [""]
    for fam, ru in G10.FAMILY_RU10.items():
        out += [f"## Семейство {fam}. {ru} ({len(G10.family_nodes(fam))} узлов, новых {int((d10['fam'] == fam).sum())})", "", D10.contribution_table(df, fam), "", DOC.table(D10.HEAD10, D10.family_rows(df, fam)), ""]
    named, bases = names_and_bases(nm, de, df)
    out += ["## Шарп по годам (close; названные точки и их основы без дивидендов; по сохранённым рядам)", "",
            DOC.table(["точка"] + [str(y) for y in DOC.YEARS] + ["2015–2021"], [[n + (D10.DAGGER if int(by.loc[n, "krug"]) == 9 else "")] + year_cells(n, root) for n in named + bases]), "",
            "«—»: ряд не сохранён — точка круга 9 (†), посчитанная до исправления единиц VTBR; её значения — только в реестре (как есть).", ""]
    out += ["## Правила и данные круга 10", "", *RULES10, ""]
    out += ["## Что лучше и хуже основы по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug10.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug10.md"
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, opened10() if opened is None else opened)
