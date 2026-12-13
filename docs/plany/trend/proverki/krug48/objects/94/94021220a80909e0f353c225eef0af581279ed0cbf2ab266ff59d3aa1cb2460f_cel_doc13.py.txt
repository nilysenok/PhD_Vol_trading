"""Т-009, Л41: генерация CEL_KRUG13.md из реестра (круги 1–13), `cel/vol_krug13.json`, текста `cel/vyvody_krug13.md` и сохранённых рядов. Кандидаты — по карточке («К воротам», названо до счёта):
S4 — главный (лучшая по K_k допущенная точка GB–GE) и по одной на GB, GC, GD, GE; S3 — лучшая по K_k допущенная точка GA, у которой доля прибыльных дней на разработке (`wr_t`) выше, чем у S3f (в паре с S4
открытия 55). Порядок: меньшее K_k, затем проще, затем выше Шарп разработки («Уточнения 9»), затем меньший номер. Ряд кандидата на разработке побитно равен ряду уже открытой точки (имена — из `cel/vorota.csv`,
первые `OPENED_BEFORE[13]` открытий) или другого кандидата — берётся следующая по K_k (в семействе; для главного — в круге); отпавшие и замены названы в документе. K_k узла — среднее `mera_k` узла и его соседей
по решётке круга 13. Таблицы — в блоках ``` шириной ≤ 60 знаков: длинные имена вынесены в перечень «id → имя»."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_doc12 as DOC12  # noqa: E402
import cel_doc13b as B13  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC13 = R.CEL.parent / "CEL_KRUG13.md"
FAMS = list(G13.FAMILY_RU13)
S4_FAMS = FAMS[1:]
MAIN, S3ROLE = "главный S4 (круг 13)", "S3 из GA (доля прибыльных дней выше S3f)"
fingerprint, series_path, OTKR = DOC12.fingerprint, DOC12.series_path, DOC12.OTKR


def load_stats():
    return json.loads(R13.VOL13.read_text(encoding="utf-8")) if R13.VOL13.exists() else {}


def own_names(df):
    """Точки круга 13 (строки реестра), S3f и точки сравнения: их ряды — `cel/<имя>/`."""
    return set(df.loc[df["krug"] == 13, "name"]) | set(G13.REF13) | {G13.S3_FIXED}


def node_rows(df):
    """Строки узлов семейств круга 13 с K_k по решётке круга 13: DataFrame (name, fam, kk, K_k, cx, sharpe, wr_t, num, admitted)."""
    by, allp, out = df.set_index("name", drop=False), G13.all_by_name13(), []
    for fam in FAMS:
        for n in G13.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G13.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "wr_t": float(r["wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def ranked(df):
    d = node_rows(df)
    return d[d["admitted"]].sort_values(["kk", "cx", "nsh", "num"])


def select13(df, opened, root=R.CEL, ensure=None):
    """({роль: точка}, [(отпавшая точка, роль, с чем совпал ряд)]). opened — пары (S3, S4) открытых до круга. Ряд, побитно равный ряду открытой точки той же стратегии или названного кандидата, отпадает.
    ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, fp = own_names(df), {}
    by = df.set_index("name")

    def fprint(n):
        p = series_path(n, names, root)
        if not p.exists() and ensure is not None:
            ensure(n)
        return fp.setdefault(n, fingerprint(p))

    named, dropped, r = {}, [], ranked(df)
    opened_of = {"S3": [p[0] for p in opened], "S4": [p[1] for p in opened]}

    chosen = {"S3": [], "S4": []}

    def pick(role, cand, strat):
        for n in cand["name"]:
            same = next((x for x in opened_of[strat] + chosen[strat] if x == n or fprint(x) == fprint(n)), None)
            if same is None:
                named[role] = n
                chosen[strat].append(n)
                return
            dropped.append((n, role, same))

    s4 = r[r["fam"].isin(S4_FAMS)]
    pick(MAIN, s4, "S4")
    for fam in S4_FAMS:
        pick(f"семейство {fam}", s4[s4["fam"] == fam], "S4")
    ga = r[(r["fam"] == "GA") & (r["wr_t"] > float(by.loc[G13.S3_FIXED, "wr_t"]))]
    pick(S3ROLE, ga, "S3")
    return named, dropped


def head_text(df, nodes):
    d = df[df["krug"] == 13]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 13 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. Сочетаний по перечню {len(nodes)} (карточка: 61); из них в реестре "
            f"кругов 1–12 уже были {len(nodes) - len(div)}. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены "
            "справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без "
            "дивидендов, у точек с `dv` рядом — те же точки без них.")


def cand_text(named, dropped, ids):
    out = ["Роли: " + "; ".join(f"{role} — {ids[n]}" for role, n in named.items()) + ".", ""]
    out += [f"- Замена: отпала {ids.get(n, n)} ({role}): " + ("точка уже названа выше" if x == n and n in named.values() else "точка уже открыта" if x == n
                                                           else f"ряд на разработке побитно равен ряду точки {ids.get(x, x)}") + "; взята следующая по K_k." for n, role, x in dropped]
    return out + ([""] if dropped else [])


def notes_lines(df, ids):
    out, d = [], df[(df["krug"] == 13) & df["fam"].isin(FAMS)]
    for fam in FAMS:
        x = d[d["fam"] == fam].sort_values(["K_k", "num"])
        if len(x) and not x.iloc[0]["admitted"]:
            r = x.iloc[0]
            out.append(f"- {fam}: лучшая по K_k точка {ids.get(r['name'], r['name'])} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(r)}.")
    return out


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), load_stats()
    nodes = [n for f in FAMS for n in G13.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 13
    ids, names = B13.make_ids(), own_names(df)
    named, dropped = select13(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands = list(named.values())
    show = [G13.S3_FIXED, *G13.REF13, *cands]
    out = ["# CEL_KRUG13 — круг 13, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S3f — закреплённая S3; R48, R55 — точки открытий 48 и 55)", "", B13.B11.legend(ids, show), ""]
    out += ["Шесть показателей, отставания, половины, next, допуск, экспозиция, веса и волатильность (кандидаты S4 — отношения к R48 и R55; кандидат S3 — разность с S3f):", ""]
    for role in named:
        fam = "GA" if role == S3ROLE else "GB"
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B13.blocks_of(by, ids, stats, [named[role]], fam) for b in (x, "")]
    out += cand_text(named, dropped, ids) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против S3f (GA) и R48 (GB–GE)", "", B13.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G13.FAMILY_RU13[fam]} ({len(G13.family_nodes(fam))} узлов)", ""] + B13.family_blocks(by, ids, stats, fam) + [""]
    out += ["## Шарп и экспозиция по годам названных точек и точек сравнения (по сохранённым рядам)", "", *B13.year_blocks(by, ids, [G13.S3_FIXED, *G13.REF13, *cands], root, path_of), ""]
    out += ["## Правила и данные круга 13", "", *B13.RULES13, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug13.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug13.md"
    op = V.opened_pairs(13) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
