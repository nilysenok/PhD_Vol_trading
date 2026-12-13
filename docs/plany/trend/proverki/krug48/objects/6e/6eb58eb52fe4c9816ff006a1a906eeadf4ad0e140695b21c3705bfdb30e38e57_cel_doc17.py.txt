"""Т-009, Л45: генерация CEL_KRUG17.md из реестра (круги 1–17), `cel/vol_krug17.json`, текста `cel/vyvody_krug17.md` и сохранённых рядов. Кандидаты — по карточке («К воротам», названо до счёта): S4 — по одной лучшей
по K_k допущенной точке S4 на LB (без условия на долю прибыльных дней), LC, LD, LE (с условием: доля прибыльных дней на разработке `wr_t` выше, чем у основы, не меньше чем на 0,1 п. п.), каждая с S3f; S3 — лучшая
точка LA и лучшая точка S3 из LC (обе с условием; LA читается с условием — задание Л45, п. 3), каждая с S4u. Порядок — умолчание У6 (`cel_doc14.order14`). Не открывается кандидат, у которого доля общих дней в
позиции и корреляция дневных рядов с уже открытой точкой той же стратегии не меньше 0,99 каждая (`cel_doc14.overlap`): берётся следующий в семействе. Открытые точки — первые `OPENED_BEFORE[17]` строк
`cel/vorota.csv`, у которых есть сохранённый ряд (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`). Отдельно названы четыре точки LD (фильтр × режим выхода)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc16 as DOC16  # noqa: E402
import cel_doc17b as B17  # noqa: E402
import cel_doc17c as C17  # noqa: E402
import cel_grid17 as G17  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC17 = R.CEL.parent / "CEL_KRUG17.md"
VOL17 = R.CEL / "vol_krug17.json"
FAMS = list(G17.FAMILY_RU17)
MIN_GAIN = 0.1                                                                    # п. п. доли прибыльных дней против основы (условие карточки, Уточнения 13)
ROLES = [("семейство LB", "S4", "LB", False), ("семейство LC", "S4", "LC", True), ("семейство LD", "S4", "LD", True), ("семейство LE", "S4", "LE", True), ("S3 из LA", "S3", "LA", True), ("S3 из LC", "S3", "LC", True)]
series_path, OTKR, load_json = DOC16.series_path, DOC16.OTKR, DOC16.load_json


def own_names(df):
    """Точки круга 17 (строки реестра), четыре основы, все узлы семейств и их основы без дивидендов: их ряды — `cel/<имя>/`."""
    nodes = {n for f in FAMS for n in G17.family_nodes(f)}
    return set(df.loc[df["krug"] == 17, "name"]) | set(G17.BASES.values()) | nodes | set(df.loc[df["name"].isin(nodes), "base"])


def node_rows(df):
    """Строки узлов семейств круга 17 с K_k по решётке круга 17: DataFrame (name, fam, strat, kk, K_k, cx, sharpe, wr_t, wr_base, num, admitted, nsh)."""
    by, allp, out = df.set_index("name", drop=False), G17.all_by_name17(), []
    for fam in FAMS:
        for n in G17.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G17.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "strat": allp[n].strat, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "wr_t": float(r["wr_t"]),
                        "wr_base": float(by.loc[G17.base_of(n), "wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def gains(nr):
    """Строки узлов с условием карточки: доля прибыльных дней выше основы не меньше чем на MIN_GAIN п. п. (с запасом на округление 1e-9)."""
    return nr[nr["wr_t"] - nr["wr_base"] >= MIN_GAIN - 1e-9]


def select17(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала, доля, корр.)], over {роль: (имя открытой, доля, корр.)}, none [роли без кандидата]). Роли — `ROLES`. opened — пары (S3, S4) открытых до
    круга. ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, nr = own_names(df), node_rows(df)
    adm = nr[nr["admitted"]]
    opened_of = {"S3": list(dict.fromkeys(p[0] for p in opened)), "S4": list(dict.fromkeys(p[1] for p in opened))}
    named, dropped, over, none, chosen = {}, [], {}, [], {"S3": [], "S4": []}

    def path(n):
        p = series_path(n, names, root)
        if not p.exists() and ensure is not None and n in names:
            ensure(n)
        return p

    def check(n, strat):
        res = [(x, *DOC14.overlap(path(n), path(x))) for x in opened_of[strat] if x != n and path(x).exists()]
        top = max(res, key=lambda t: t[2], default=None)
        hit = next((t for t in sorted(res, key=lambda t: -t[2]) if t[1] >= DOC14.OVERLAP and t[2] >= DOC14.OVERLAP), None)
        return hit, top

    for role, strat, fam, need in ROLES:
        rows = adm[(adm["strat"] == strat) & (adm["fam"] == fam)]
        rows = gains(rows) if need else rows
        for n in DOC14.order14(rows):
            if n in opened_of[strat] or n in chosen[strat]:
                dropped.append((n, role, n if n in opened_of[strat] else "назван", 1.0, 1.0))
                continue
            hit, top = check(n, strat)
            if hit is None:
                named[role], over[role] = n, top
                chosen[strat].append(n)
                break
            dropped.append((n, role, *hit))
        else:
            none.append(role)
    return named, dropped, over, none


def stats17():
    """Статистика точек: `cel/vol_krug17.json` (точки круга 17 и основы) и `cel/vol_krug15.json` (узлы LB, уже бывшие в реестре: волатильность и веса; заходов в отбор у них нет)."""
    return {**load_json(R.CEL / "vol_krug15.json"), **load_json(VOL17)}


def head_text(df, nodes):
    d = df[df["krug"] == 17]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 17 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"новых точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. Сочетаний по перечню {len(nodes)} (карточка: 31); из них в реестре "
            f"кругов 1–16 уже были {len(nodes) - len(div)}. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены "
            "справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без "
            "дивидендов, у точек с `dv` рядом — те же точки без них.")


def cand_text(named, dropped, over, none, ids, opened):
    out = DOC14.cand_text(dict(named), dropped, over, [], ids, opened)[:-1]
    out += [f"- Семейство без кандидата: {r} (нет допущенной точки с долей прибыльных дней выше основы не меньше чем на {MIN_GAIN} п. п., не совпадающей с открытой)." for r in none if r != "семейство LB"]
    out += [f"- Семейство без кандидата: {r} (нет допущенной точки, не совпадающей с открытой)." for r in none if r == "семейство LB"]
    return out + [""]


def notes_lines(df, ids):
    """Справочно, без условия карточки: лучшая по K_k точка каждого семейства, её разность доли прибыльных дней с основой и выполнение условия; не допущенные — причина."""
    out, nr = [], node_rows(df)
    for fam in FAMS:
        r = nr[nr["fam"] == fam].sort_values(["K_k", "num"]).iloc[0]
        gain = r["wr_t"] - r["wr_base"]
        if not r["admitted"]:
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(df.set_index('name').loc[r['name']])}.")
        else:
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %), Δприб {gain:+.2f} п. п. — условие «не меньше {MIN_GAIN} п. п.» " + ("выполнено" if gain >= MIN_GAIN - 1e-9 else "не выполнено") + ".")
    return out


def ld_section(by, ids, stats):
    """Четыре точки LD отдельно — по одной на каждое сочетание фильтра и режима выхода (для правила карточки)."""
    allp, out = G17.all_by_name17(), []
    for n in G17.family_nodes("LD"):
        p = allp[n]
        out += [f"{ids[n]}: фильтр " + ("`mf100e` (жёсткий)" if p.mf else "`mf100e50` (неполный вход)") + "; выход " + ("`xd` (раз в день)" if p.xe else "по сигналу бара") + "."]
    return out + ["", B17.legend(ids, G17.family_nodes("LD")), ""] + [b for x in B17.blocks_of(by, ids, stats, G17.family_nodes("LD")) for b in (x, "")]


def share_section(by, ids, names, path_of, stats):
    """Раздел «из чего складывается доля прибыльных дней» для основ и кандидатов (как в круге 16) и таблица выходов по цели для точек `tpG`."""
    items = [(n, C17.decompose(path_of(n)), float(by.loc[n, "wr_t"])) for n in names]
    days, prof, years, few, runs = C17.share_rows(ids, items, stats)
    blk = B17.block
    out = ["Дни в позиции (пары бумага × день за 2015–2021) и доли дней входа, выхода и прочих, %:", "", blk(["id", "дней", "вход", "выход", "прочие"], days), "",
           "Доля прибыльных дней, %: среди дней входа, выхода, прочих; по всем дням вместе (общая); среднее по 17 бумагам (ср.бум) и `wr_t` реестра:", "",
           blk(["id", "вход", "выход", "прочие", "общая", "ср.бум", "wr_t"], prof), "",
           "Доля прибыльных дней по годам, % (общая по парам):", "", blk(["id"] + [str(y)[2:] for y in C17.YEARS] + ["15-21"], years), "",
           f"Бумаги с менее чем {C17.MIN_DAYS} днями в позиции за 2015–2021: число (в том числе без дней) и доля прибыльных среди их дней, %:", "", blk(["id", "бумаг", "из них 0", "приб.%"], few), "",
           "Заходы бумаг в отбор за 2015–2021: число (по 17 бумагам), средняя длина в сессиях и в периодах пересмотра:", "", blk(["id", "заходов", "ср.длина", "ср.период"], runs)]
    tp = [(n, d, C17.tp_hits(path_of(n), stats[n]["tp_days"])) for (n, d, _) in items if n in stats and "tp_days" in stats[n]]
    if tp:
        out += ["", "Выходы по цели прибыли (`tpG`) за 2015–2021: выходов всего (последних дней позиции), дней цели (бумага в позиции в день срабатывания), доля прибыльных среди дней цели и среди всех дней выхода, %:", "",
                blk(["id", "выходов", "дней цели", "приб.цель", "приб.все"], C17.tp_rows(ids, tp))]
    return out


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), stats17()
    nodes = [n for f in FAMS for n in G17.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 17
    ids, names = B17.make_ids(), own_names(df)
    named, dropped, over, none = select17(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands = list(named.values())
    show = [*G17.BASES.values(), *cands]
    out = ["# CEL_KRUG17 — круг 17, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S4u, S4ux, S3f, S3x — основы круга)", "", B17.legend(ids, show), ""]
    out += ["Правило выбора — умолчание У6 (различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); кандидат — допущенная точка; у LC, LD, LE и S3 — с долей прибыльных дней выше основы не меньше "
            "чем на 0,1 п. п. (у LB условия на долю нет); не открывается кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой точкой той же стратегии. Шесть показателей, отставания, половины, next, "
            "допуск, экспозиция, веса и волатильность (отношения и разность доли прибыльных дней — к основе точки):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B17.blocks_of(by, ids, stats, [named[role]]) for b in (x, "")]
    out += cand_text(named, dropped, over, none, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против своих основ", "", B17.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G17.FAMILY_RU17[fam]} ({len(G17.family_nodes(fam))} узлов)", ""] + B17.family_blocks(by, ids, stats, fam) + [""]
    out += ["## LD: четыре сочетания фильтра и режима выхода", "", *ld_section(by, ids, stats)]
    out += ["## Шарп и экспозиция по годам названных точек и основ (по сохранённым рядам)", "", *B17.year_blocks(by, ids, [*G17.BASES.values(), *cands], root, path_of), ""]
    out += ["## Из чего складывается доля прибыльных дней (основы и кандидаты; по сохранённым рядам разработки)", "", *share_section(by, ids, [*G17.BASES.values(), *cands], path_of, stats), ""]
    out += ["## Правила и данные круга 17", "", *B17.RULES17, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug17.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug17.md"
    op = V.opened_pairs(17) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
