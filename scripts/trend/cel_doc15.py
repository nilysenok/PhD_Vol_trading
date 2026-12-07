"""Т-009, Л43: генерация CEL_KRUG15.md из реестра (круги 1–15), `cel/vol_krug15.json`, текста `cel/vyvody_krug15.md` и сохранённых рядов. Кандидаты — по карточке («К воротам», названо до счёта): S4 —
главный (лучшая по K_k допущенная точка JA–JD с учётом У6; если она же лучшая в своём семействе, семейство второй точки не даёт) и по одной лучшей на JA, JB, JC, JD, каждая с S3f; S3 — лучшая допущенная
точка JE с долей прибыльных дней на разработке (`wr_t`) выше, чем у S3f (в паре с S4u). Порядок — умолчание У6 (`cel_doc14.order14`: различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки,
затем проще, затем меньший номер). Не открывается кандидат, у которого на разработке доля общих дней в позиции и корреляция дневных рядов с уже открытой точкой той же стратегии не меньше 0,99 каждая
(`cel_doc14.overlap`): берётся следующий в семействе. Открытые точки — первые `OPENED_BEFORE[15]` строк `cel/vorota.csv`, у которых есть сохранённый ряд (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`)."""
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
import cel_doc15b as B15  # noqa: E402
import cel_doc15c as C15  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC15 = R.CEL.parent / "CEL_KRUG15.md"
VOL15 = R.CEL / "vol_krug15.json"
FAMS = list(G15.FAMILY_RU15)
S4_FAMS = list(B15.S4_FAMS)
MAIN, S3ROLE = "главный S4 (круг 15)", "S3 из JE (доля прибыльных дней выше S3f)"
series_path, OTKR, load_json = DOC12.series_path, DOC12.OTKR, DOC14.load_json


def own_names(df):
    """Точки круга 15 (строки реестра), S3f и S4u: их ряды — `cel/<имя>/`."""
    return set(df.loc[df["krug"] == 15, "name"]) | {G15.S3_FIXED, G15.S4U}


def node_rows(df):
    """Строки узлов семейств круга 15 с K_k по решётке круга 15: DataFrame (name, fam, kk, K_k, cx, sharpe, wr_t, num, admitted, nsh)."""
    by, allp, out = df.set_index("name", drop=False), G15.all_by_name15(), []
    for fam in FAMS:
        for n in G15.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G15.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "wr_t": float(r["wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def select15(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала, доля, корр.)], over {роль: (имя открытой, доля, корр.)}, none [роли без кандидата], rep [семейства, представленные главным]).
    opened — пары (S3, S4) открытых до круга. ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, nr = own_names(df), node_rows(df)
    by = df.set_index("name")
    adm = nr[nr["admitted"]]
    opened_of = {"S3": list(dict.fromkeys(p[0] for p in opened)), "S4": list(dict.fromkeys(p[1] for p in opened))}
    named, dropped, over, none, rep, chosen = {}, [], {}, [], [], {"S3": [], "S4": []}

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
                return
            dropped.append((n, role, *hit))
        none.append(role)

    s4 = adm[adm["fam"].isin(S4_FAMS)]
    pick(MAIN, s4, "S4")
    main_fam = None if MAIN not in named else s4.set_index("name").loc[named[MAIN], "fam"]
    for fam in S4_FAMS:
        rows = s4[s4["fam"] == fam]
        if fam == main_fam and len(rows) and DOC14.order14(rows)[0] == named[MAIN]:
            rep.append(fam)                                                      # главный — лучшая точка своего семейства: семейство второй точки не даёт
        else:
            pick(f"семейство {fam}", rows, "S4")
    pick(S3ROLE, adm[(adm["fam"] == "JE") & (adm["wr_t"] > float(by.loc[G15.S3_FIXED, "wr_t"]))], "S3")
    return named, dropped, over, none, rep


def head_text(df, nodes):
    d = df[df["krug"] == 15]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 15 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. Сочетаний по перечню {len(nodes)} (карточка: 33); из них в реестре "
            f"кругов 1–14 уже были {len(nodes) - len(div)}. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены "
            "справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без "
            "дивидендов, у точек с `dv` рядом — те же точки без них.")


def cand_text(named, dropped, over, none, rep, ids, opened):
    out = DOC14.cand_text({r: n for r, n in named.items()}, dropped, over, [], ids, opened)[:-1]
    out += [f"- Семейство {f}: представлено главным вариантом (он же лучшая допущенная точка семейства), второй точки семейство не даёт." for f in rep]
    out += [f"- Семейство без кандидата: {r} (нет допущенной точки, не совпадающей с открытой)." for r in none]
    return out + [""]


def notes_lines(df, ids):
    out, d = [], df[(df["krug"] == 15) & df["fam"].isin(FAMS)]
    for fam in FAMS:
        x = d[d["fam"] == fam].sort_values(["K_k", "num"])
        if len(x) and not x.iloc[0]["admitted"]:
            r = x.iloc[0]
            out.append(f"- {fam}: лучшая по K_k точка {ids.get(r['name'], r['name'])} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(r)}.")
    return out


def share_section(by, ids, names, path_of):
    """Раздел «из чего складывается доля прибыльных дней» для S4u, S3f и кандидатов: три блока (дни, прибыльные, годы)."""
    items = [(n, C15.decompose(path_of(n)), float(by.loc[n, "wr_t"])) for n in names]
    days, prof, years = C15.share_rows(ids, items)
    blk = B15.block
    return ["Дни в позиции (пары бумага × день за 2015–2021) и доли дней входа, выхода и прочих, %:", "", blk(["id", "дней", "вход", "выход", "прочие"], days), "",
            "Доля прибыльных дней, %: среди дней входа, выхода, прочих; общая (по парам) и `wr_t` реестра (среднее по бумагам):", "", blk(["id", "вход", "выход", "прочие", "общая", "wr_t"], prof), "",
            "Доля прибыльных дней по годам, % (общая по парам):", "", blk(["id"] + [str(y)[2:] for y in C15.YEARS] + ["15-21"], years)]


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), load_json(VOL15)
    nodes = [n for f in FAMS for n in G15.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 15
    ids, names = B15.make_ids(), own_names(df)
    named, dropped, over, none, rep = select15(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands = list(named.values())
    show = [G15.S3_FIXED, G15.S4U, *cands]
    out = ["# CEL_KRUG15 — круг 15, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S3f — закреплённая S3; S4u — точка открытия 71)", "", B15.B11.legend(ids, show), ""]
    out += ["Правило выбора — умолчание У6 (различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); не открывается кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой "
            "точкой той же стратегии. Шесть показателей, отставания, половины, next, допуск, экспозиция, веса и волатильность (S4 — отношения к S4u; S3 — разность с S3f):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B15.blocks_of(by, ids, stats, [named[role]], "JE" if role == S3ROLE else "JA") for b in (x, "")]
    out += cand_text(named, dropped, over, none, rep, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против S4u (JA–JD), S3f (JE)", "", B15.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G15.FAMILY_RU15[fam]} ({len(G15.family_nodes(fam))} узлов)", ""] + B15.family_blocks(by, ids, stats, fam) + [""]
    out += ["## Шарп и экспозиция по годам названных точек и точек сравнения (по сохранённым рядам)", "", *B15.year_blocks(by, ids, [G15.S3_FIXED, G15.S4U, *cands], root, path_of), ""]
    out += ["## Из чего складывается доля прибыльных дней (S4u, S3f и кандидаты; по сохранённым рядам разработки)", "", *share_section(by, ids, [G15.S4U, G15.S3_FIXED, *cands], path_of), ""]
    out += ["## Правила и данные круга 15", "", *B15.RULES15, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug15.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug15.md"
    op = V.opened_pairs(15) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
