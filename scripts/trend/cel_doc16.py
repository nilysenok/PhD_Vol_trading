"""Т-009, Л44: генерация CEL_KRUG16.md из реестра (круги 1–16), `cel/vol_krug16.json`, текста `cel/vyvody_krug16.md` и сохранённых рядов. Кандидаты — по карточке («К воротам», названо до счёта): S4 — по одной
лучшей по K_k допущенной точке S4 на KA, KB, KC, KD, KE, у которой доля прибыльных дней на разработке (`wr_t`) выше, чем у её основы (иначе семейство точки S4 не даёт), каждая с S3f; S3 — две лучшие по K_k допущенные
точки S3 из разных семейств с долей прибыльных дней выше, чем у их основы, каждая с S4u. Порядок — умолчание У6 (`cel_doc14.order14`: различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки,
затем проще, затем меньший номер). Не открывается кандидат, у которого на разработке доля общих дней в позиции и корреляция дневных рядов с уже открытой точкой той же стратегии не меньше 0,99 каждая
(`cel_doc14.overlap`): берётся следующий в семействе (у S3 — следующий в порядке при том же условии «из разных семейств»). Открытые точки — первые `OPENED_BEFORE[16]` строк `cel/vorota.csv`, у которых есть
сохранённый ряд (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_doc12 as DOC12  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc16b as B16  # noqa: E402
import cel_doc16c as C16  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC16 = R.CEL.parent / "CEL_KRUG16.md"
VOL16 = R.CEL / "vol_krug16.json"
FAMS = list(G16.FAMILY_RU16)
S3_1, S3_2 = "S3 №1 (доля прибыльных дней выше основы)", "S3 №2 (другое семейство)"
series_path, OTKR, load_json = DOC12.series_path, DOC12.OTKR, DOC14.load_json


def own_names(df):
    """Точки круга 16 (строки реестра) и четыре основы: их ряды — `cel/<имя>/`."""
    return set(df.loc[df["krug"] == 16, "name"]) | set(G16.BASES.values())


def node_rows(df):
    """Строки узлов семейств круга 16 с K_k по решётке круга 16: DataFrame (name, fam, strat, kk, K_k, cx, sharpe, wr_t, wr_base, num, admitted, nsh)."""
    by, allp, out = df.set_index("name", drop=False), G16.all_by_name16(), []
    for fam in FAMS:
        for n in G16.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G16.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "strat": allp[n].strat, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "wr_t": float(r["wr_t"]),
                        "wr_base": float(by.loc[allp[n].bs, "wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def select16(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала, доля, корр.)], over {роль: (имя открытой, доля, корр.)}, none [роли без кандидата]). Роли: «семейство KA»…«семейство KE» (S4) и две S3.
    opened — пары (S3, S4) открытых до круга. ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, nr = own_names(df), node_rows(df)
    adm = nr[nr["admitted"] & (nr["wr_t"] > nr["wr_base"])]
    opened_of = {"S3": list(dict.fromkeys(p[0] for p in opened)), "S4": list(dict.fromkeys(p[1] for p in opened))}
    named, dropped, over, none, chosen = {}, [], {}, [], {"S3": [], "S4": []}

    def path(n):
        p = series_path(n, names, root)
        if not p.exists() and ensure is not None and n in names:
            ensure(n)
        return p

    def check(n, strat):
        """Совпадение с уже открытой точкой (≥ 0,99 по обоим показателям) → (имя, доля, корр.); иначе None; наибольшая корреляция — во втором значении."""
        res = [(x, *DOC14.overlap(path(n), path(x))) for x in opened_of[strat] if x != n and path(x).exists()]
        top = max(res, key=lambda t: t[2], default=None)
        hit = next((t for t in sorted(res, key=lambda t: -t[2]) if t[1] >= DOC14.OVERLAP and t[2] >= DOC14.OVERLAP), None)
        return hit, top

    def pick(role, rows, strat):
        for n in DOC14.order14(rows):
            if n in opened_of[strat] or n in chosen[strat]:
                dropped.append((n, role, n if n in opened_of[strat] else "назван", 1.0, 1.0))
                continue
            hit, top = check(n, strat)
            if hit is None:
                named[role], over[role] = n, top
                chosen[strat].append(n)
                return n
            dropped.append((n, role, *hit))
        none.append(role)

    s4, s3 = adm[adm["strat"] == "S4"], adm[adm["strat"] == "S3"]
    for fam in FAMS:
        pick(f"семейство {fam}", s4[s4["fam"] == fam], "S4")
    first = pick(S3_1, s3, "S3")
    fam1 = None if first is None else s3.set_index("name").loc[first, "fam"]
    pick(S3_2, s3[s3["fam"] != fam1] if fam1 else s3, "S3")
    return named, dropped, over, none


def head_text(df, nodes):
    d = df[df["krug"] == 16]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 16 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. Сочетаний по перечню {len(nodes)} (карточка: 36); из них в реестре "
            f"кругов 1–15 уже были {len(nodes) - len(div)}. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены "
            "справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без "
            "дивидендов, у точек с `dv` рядом — те же точки без них.")


def cand_text(named, dropped, over, none, ids, opened):
    out = DOC14.cand_text(dict(named), dropped, over, [], ids, opened)[:-1]
    out += [f"- Семейство без кандидата: {r} (нет допущенной точки с долей прибыльных дней выше основы, не совпадающей с открытой)." for r in none]
    return out + [""]


def notes_lines(df, ids):
    """Лучшие по K_k точки семейств, не допущенные или без выигрыша в доле прибыльных дней против основы: причина одной строкой."""
    out, nr = [], node_rows(df)
    for fam in FAMS:
        x = nr[nr["fam"] == fam].sort_values(["K_k", "num"])
        r = x.iloc[0]
        if not r["admitted"]:
            row = df.set_index("name").loc[r["name"]]
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(row)}.")
        elif r["wr_t"] <= r["wr_base"]:
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %) не повышает долю прибыльных дней против основы ({r['wr_t']:.2f} % против {r['wr_base']:.2f} %).")
    return out


def share_section(by, ids, names, path_of, stats):
    """Раздел «из чего складывается доля прибыльных дней» для основ и кандидатов: блоки дней, прибыльных, годов, малых бумаг и заходов в отбор."""
    items = [(n, C16.decompose(path_of(n)), float(by.loc[n, "wr_t"])) for n in names]
    days, prof, years, few, runs = C16.share_rows(ids, items, stats)
    blk = B16.block
    return ["Дни в позиции (пары бумага × день за 2015–2021) и доли дней входа, выхода и прочих, %:", "", blk(["id", "дней", "вход", "выход", "прочие"], days), "",
            "Доля прибыльных дней, %: среди дней входа, выхода, прочих; по всем дням вместе (общая); среднее по 17 бумагам (ср.бум) и `wr_t` реестра:", "",
            blk(["id", "вход", "выход", "прочие", "общая", "ср.бум", "wr_t"], prof), "",
            "Доля прибыльных дней по годам, % (общая по парам):", "", blk(["id"] + [str(y)[2:] for y in C16.YEARS] + ["15-21"], years), "",
            f"Бумаги с менее чем {C16.MIN_DAYS} днями в позиции за 2015–2021: число (в том числе без дней) и доля прибыльных среди их дней, %:", "", blk(["id", "бумаг", "из них 0", "приб.%"], few), "",
            "Заходы бумаг в отбор за 2015–2021: число (по 17 бумагам), средняя длина в сессиях и в периодах пересмотра:", "", blk(["id", "заходов", "ср.длина", "ср.период"], runs)]


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), load_json(VOL16)
    nodes = [n for f in FAMS for n in G16.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 16
    ids, names = B16.make_ids(), own_names(df)
    named, dropped, over, none = select16(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands = list(named.values())
    show = [*G16.BASES.values(), *cands]
    out = ["# CEL_KRUG16 — круг 16, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S4u, S4ux, S3f, S3x — основы круга)", "", B16.legend(ids, show), ""]
    out += ["Правило выбора — умолчание У6 (различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); кандидат — допущенная точка с долей прибыльных дней выше основы; не открывается "
            "кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой точкой той же стратегии. Шесть показателей, отставания, половины, next, допуск, экспозиция, веса и волатильность "
            "(отношения и разность доли прибыльных дней — к основе точки):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B16.blocks_of(by, ids, stats, [named[role]]) for b in (x, "")]
    out += cand_text(named, dropped, over, none, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против своих основ", "", B16.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G16.FAMILY_RU16[fam]} ({len(G16.family_nodes(fam))} узлов)", ""] + B16.family_blocks(by, ids, stats, fam) + [""]
    out += ["## Шарп и экспозиция по годам названных точек и основ (по сохранённым рядам)", "", *B16.year_blocks(by, ids, [*G16.BASES.values(), *cands], root, path_of), ""]
    out += ["## Из чего складывается доля прибыльных дней (основы и кандидаты; по сохранённым рядам разработки)", "", *share_section(by, ids, [*G16.BASES.values(), *cands], path_of, stats), ""]
    out += ["## Правила и данные круга 16", "", *B16.RULES16, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug16.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug16.md"
    op = V.opened_pairs(16) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
