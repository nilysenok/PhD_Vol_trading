"""Т-009, Л42: генерация CEL_KRUG14.md из реестра (круги 1–14), `cel/vol_krug14.json`, `cel/pauzy_krug14.json`, текста `cel/vyvody_krug14.md` и сохранённых рядов. Кандидаты — по карточке («К воротам», названо до
счёта): S4 — главный (лучшая по K_k допущенная точка HA–HF) и по одной на HA…HF, каждая с S3f; S3 — лучшая допущенная точка HG с долей прибыльных дней на разработке (`wr_t`) выше, чем у S3f (в паре с S4
открытия 64). Порядок — умолчание У6: различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки, затем проще, затем меньший номер (`order14`; после выбора точки порядок оставшихся строится
заново). Не открывается кандидат, у которого на разработке доля общих дней в позиции (дни входят в портфельный ряд с ненулевой позицией; доля = общих дней / дней хотя бы одной из двух точек) и корреляция
дневных рядов (портфель 1/17 после комиссии, исполнение close) с уже открытой точкой той же стратегии не меньше 0,99 каждая: берётся следующий в семействе. Открытые точки — первые `OPENED_BEFORE[14]` строк
`cel/vorota.csv`, у которых есть сохранённый ряд (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`). Таблицы — в блоках ``` шириной ≤ 60 знаков: длинные имена вынесены в перечень «id → имя»."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_doc12 as DOC12  # noqa: E402
import cel_doc14b as B14  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC14 = R.CEL.parent / "CEL_KRUG14.md"
VOL14, PAUSE14 = R.CEL / "vol_krug14.json", R.CEL / "pauzy_krug14.json"
FAMS = list(G14.FAMILY_RU14)
S4_FAMS = FAMS[:6]
MAIN, S3ROLE = "главный S4 (круг 14)", "S3 из HG (доля прибыльных дней выше S3f)"
TOL_K, OVERLAP = 0.005, 0.99
series_path, OTKR = DOC12.series_path, DOC12.OTKR


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def own_names(df):
    """Точки круга 14 (строки реестра), S3f, S4b и S4c: их ряды — `cel/<имя>/`."""
    return set(df.loc[df["krug"] == 14, "name"]) | {G14.S3_FIXED, G14.S4B, G14.S4C}


def node_rows(df):
    """Строки узлов семейств круга 14 с K_k по решётке круга 14: DataFrame (name, fam, kk, K_k, cx, sharpe, wr_t, num, admitted, nsh)."""
    by, allp, out = df.set_index("name", drop=False), G14.all_by_name14(), []
    for fam in FAMS:
        for n in G14.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G14.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "wr_t": float(r["wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def order14(d):
    """Имена по порядку выбора (У6): из оставшихся — те, у кого K_k меньше наименьшего + 0,5 п. п. (равенство); среди них выше Шарп, затем проще, затем меньший номер; повтор для оставшихся."""
    d, out = d.copy(), []
    while len(d):
        m = d["kk"].min()
        eq = d[(d["kk"] - m < TOL_K) | (d["kk"] == m)]
        best = eq.sort_values(["nsh", "cx", "num"]).iloc[0]["name"]
        out.append(best)
        d = d[d["name"] != best]
    return out


@functools.lru_cache(maxsize=None)
def _daily(path, mtime):
    wc, _ = R.load_series(Path(path))
    rows = M.rows_of(wc, *R.WIN["full"])
    net = (wc.G[rows] - wc.C[rows]) @ np.full(M.NT, 1.0 / M.NT)
    return pd.DataFrame({"net": net, "pos": (np.abs(wc.P[rows]).sum(axis=1) > 0)}, index=pd.DatetimeIndex(wc.dates[rows]))


def daily(path):
    return _daily(str(path), Path(path).stat().st_mtime_ns)


def overlap(pa, pb):
    """(доля общих дней в позиции, корреляция дневных рядов) двух сохранённых рядов разработки: доля = дней с позицией у обеих / дней с позицией хотя бы у одной; ряд без разброса — корреляция −1 (не совпадает)."""
    a, b = daily(pa).align(daily(pb), join="inner")
    both, either = int((a["pos"] & b["pos"]).sum()), int((a["pos"] | b["pos"]).sum())
    share = both / either if either else 0.0
    sa, sb = float(a["net"].std()), float(b["net"].std())
    corr = float(np.corrcoef(a["net"], b["net"])[0, 1]) if sa > 0 and sb > 0 else -1.0
    return share, corr


def select14(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала: имя открытой точки или None, доля, корреляция)], over {роль: (имя открытой, доля, корр.)} — наибольшая корреляция с открытой точкой,
    none [роли без кандидата]). opened — пары (S3, S4) открытых до круга. ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, nr = own_names(df), node_rows(df)
    by = df.set_index("name")
    adm = nr[nr["admitted"]]
    opened_of = {"S3": list(dict.fromkeys(p[0] for p in opened)), "S4": list(dict.fromkeys(p[1] for p in opened))}
    named, dropped, over, none, chosen = {}, [], {}, [], {"S3": [], "S4": []}

    def path(n):
        p = series_path(n, names, root)
        if not p.exists() and ensure is not None and n in names:
            ensure(n)
        return p

    def check(n, strat):
        """Совпадение с уже открытой точкой (≥ 0,99 по обоим показателям) → (имя, доля, корр.); иначе None; наибольшая корреляция — во втором значении."""
        res = [(x, *overlap(path(n), path(x))) for x in opened_of[strat] if x != n and path(x).exists()]
        top = max(res, key=lambda t: t[2], default=None)
        hit = next((t for t in sorted(res, key=lambda t: -t[2]) if t[1] >= OVERLAP and t[2] >= OVERLAP), None)
        return hit, top

    def pick(role, rows, strat):
        for n in order14(rows):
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
    for fam in S4_FAMS:
        pick(f"семейство {fam}", s4[s4["fam"] == fam], "S4")
    pick(S3ROLE, adm[(adm["fam"] == "HG") & (adm["wr_t"] > float(by.loc[G14.S3_FIXED, "wr_t"]))], "S3")
    return named, dropped, over, none


def head_text(df, nodes):
    d = df[df["krug"] == 14]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 14 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. Сочетаний по перечню {len(nodes)} (карточка: 51); из них в реестре "
            f"кругов 1–13 уже были {len(nodes) - len(div)}. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены "
            "справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без "
            "дивидендов, у точек с `dv` рядом — те же точки без них.")


def cand_text(named, dropped, over, none, ids, opened):
    num = {}
    for i, (a, b) in enumerate(opened, 1):
        num.setdefault(a, i)
        num.setdefault(b, i)
    out = ["Роли: " + "; ".join(f"{role} — {ids[n]}" for role, n in named.items()) + ".", ""]
    out += [f"- Замена: отпала {ids.get(n, n)} ({role}): " + ("точка уже открыта" if x == n else "точка уже названа выше" if x == "назван" else
                                                           f"доля общих дней {sh:.3f}, корреляция {c:.3f} с открытой точкой №{num.get(x, '?')} `{x}`") + "; взята следующая по правилу У6." for n, role, x, sh, c in dropped]
    out += [f"- Наибольшая корреляция кандидата ({role}: {ids[named[role]]}) с открытой точкой №{num.get(x, '?')} `{x}`: доля общих дней {sh:.3f}, корреляция {c:.3f}." for role, (x, sh, c) in ((r, v) for r, v in over.items() if v)]
    out += [f"- Семейство без кандидата: {r} (нет допущенной точки, не совпадающей с открытой)." for r in none]
    return out + [""]


def notes_lines(df, ids):
    out, d = [], df[(df["krug"] == 14) & df["fam"].isin(FAMS)]
    for fam in FAMS:
        x = d[d["fam"] == fam].sort_values(["K_k", "num"])
        if len(x) and not x.iloc[0]["admitted"]:
            r = x.iloc[0]
            out.append(f"- {fam}: лучшая по K_k точка {ids.get(r['name'], r['name'])} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(r)}.")
    return out


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), load_json(VOL14)
    nodes = [n for f in FAMS for n in G14.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 14
    ids, names = B14.make_ids(), own_names(df)
    named, dropped, over, none = select14(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands = list(named.values())
    show = [G14.S3_FIXED, G14.S4B, G14.S4C, *cands]
    out = ["# CEL_KRUG14 — круг 14, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S3f — закреплённая S3; R64 — точка открытия 64, R64c — та же с `mf100e`)", "", B14.B11.legend(ids, show), ""]
    out += ["Правило выбора — умолчание У6 (различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); не открывается кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой "
            "точкой той же стратегии. Шесть показателей, отставания, половины, next, допуск, экспозиция, веса и волатильность (S4 — отношения к R64; S3 — разность с S3f):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B14.blocks_of(by, ids, stats, [named[role]], "HG" if role == S3ROLE else "HA") for b in (x, "")]
    out += cand_text(named, dropped, over, none, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против R64 (HA–HF), S3f (HG)", "", B14.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G14.FAMILY_RU14[fam]} ({len(G14.family_nodes(fam))} узлов)", ""] + B14.family_blocks(by, ids, stats, fam) + [""]
        if fam == "HB":
            out += ["Входы, отменённые паузой (полоса перевернулась вверх в паузе), по годам, сумма по 17 бумагам:", "", B14.pause_block(ids, load_json(PAUSE14)), ""]
    out += ["## Шарп и экспозиция по годам названных точек и точек сравнения (по сохранённым рядам)", "", *B14.year_blocks(by, ids, [G14.S3_FIXED, G14.S4B, G14.S4C, *cands], root, path_of), ""]
    out += ["## Правила и данные круга 14", "", *B14.RULES14, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug14.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug14.md"
    op = V.opened_pairs(14) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
