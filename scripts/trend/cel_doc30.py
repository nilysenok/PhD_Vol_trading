"""Т-009, Л62: генерация CEL_KRUG30.md из реестра (круги 1–30), `cel/vol_krug30.json`, текста `cel/vyvody_krug30.md` и сохранённых рядов. Кандидаты — по карточке («К воротам» круга 30, названо до счёта): по одной
лучшей по K_k допущенной точке на семейство (ZA, ZB, ZC — только S4) с условиями: доля прибыльных дней на разработке `wr_t` выше, чем у S4w (51,69 %), не меньше чем на 0,1 п. п.; Шарп разработки и доходность
(календарная шкала, `ret_k`) не ниже цели S4 (0,92 и 14,8 %); пара — с S3h. Порядок — умолчание У6 (`cel_doc14.order14`). Не открывается кандидат, у которого доля общих дней в позиции и корреляция дневных рядов
с уже открытой точкой S4 не меньше 0,99 каждая (`cel_doc14.overlap`): берётся следующий в семействе. Открытые точки — первые `OPENED_BEFORE[30]` строк `cel/vorota.csv`, у которых есть сохранённый ряд
(`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`). Точки, не названные правилом, в выбор не входят. Отбор кандидатов — как в круге 29 (`cel_doc29.select29`), по узлам круга 30. В начале — десять первых основ
сигнала ZA по реестру разработки (`cel_pick30.top_rows`) и три выбранные."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc19 as DOC19  # noqa: E402
import cel_doc27 as DOC27  # noqa: E402
import cel_doc29 as DOC29  # noqa: E402
import cel_doc30b as B30  # noqa: E402
import cel_doc30c as C30  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_pick30 as PK  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC30 = R.CEL.parent / "CEL_KRUG30.md"
VOL30 = R.CEL / "vol_krug30.json"
FAMS = list(G30.FAMILY_RU30)
MIN_GAIN = DOC19.MIN_GAIN
ROLES = [(f"S4 из {f}", "S4", f, True) for f in FAMS]
series_path, load_json, gains, reach_targets = DOC27.series_path, DOC27.load_json, DOC27.gains, DOC27.reach_targets
SHOW = (G30.S4W,)                                                                # основа — ряды и показатели «рядом»


def own_names(df):
    """Точки круга 30 (строки реестра: узлы и основы без дивидендов): их ряды — `cel/<имя>/`; S4w и точки прежних кругов — из `cel/<имя>/` либо `cel/otkr_razrabotka/<имя>/`."""
    return set(df.loc[df["krug"] == 30, "name"])


def node_rows(df):
    """Строки узлов семейств круга 30 с K_k по решётке круга 30: DataFrame (name, fam, strat, kk, K_k, cx, sharpe, ret_k, wr_t, wr_base, num, admitted, nsh); wr_base — `wr_t` S4w."""
    by, allp, out = df.set_index("name", drop=False), G30.all_by_name30(), []
    for fam in FAMS:
        for n in G30.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G30.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "strat": allp[n].strat, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "ret_k": float(r["ret_k"]),
                        "wr_t": float(r["wr_t"]), "wr_base": float(by.loc[G30.base_of(n), "wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def select30(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала, доля, корр.)], over {роль: (имя открытой, доля, корр.)}, none [роли без кандидата]). Правило — как `cel_doc29.select29`
    (узлы круга 30, `ROLES`, ряды `own_names`); ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, nr = own_names(df), node_rows(df)
    adm = nr[nr["admitted"]]
    opened_s4, named, dropped, over, none, chosen = list(dict.fromkeys(p[1] for p in opened)), {}, [], {}, [], []

    def path(n):
        p = series_path(n, names, root)
        if not p.exists() and ensure is not None and n in names:
            ensure(n)
        return p

    def check(n):
        res = [(x, *DOC14.overlap(path(n), path(x))) for x in opened_s4 if x != n and path(x).exists()]
        top = max(res, key=lambda t: t[2], default=None)
        hit = next((t for t in sorted(res, key=lambda t: -t[2]) if t[1] >= DOC14.OVERLAP and t[2] >= DOC14.OVERLAP), None)
        return hit, top

    for role, strat, fam, _ in ROLES:
        rows = reach_targets(gains(adm[(adm["strat"] == strat) & (adm["fam"] == fam)]))
        for n in DOC14.order14(rows):
            if n in opened_s4 or n in chosen:
                dropped.append((n, role, n if n in opened_s4 else "назван", 1.0, 1.0))
                continue
            hit, top = check(n)
            if hit is None:
                named[role], over[role] = n, top
                chosen.append(n)
                break
            dropped.append((n, role, *hit))
        else:
            none.append(role)
    return named, dropped, over, none


def stats30():
    """Статистика точек: прежние файлы (S4w и его основа без дивидендов; `_S4w` — пустые места основы) и `cel/vol_krug30.json` (точки круга 30)."""
    return {**DOC29.stats29(), **load_json(VOL30)}


def bases_text(df):
    """Строки: десять первых основ сигнала по реестру разработки (карточка, Г63) с `wr_t`, Шарпом и пометкой «выбрана» / «пропущена: поля» (основа с собственным отбором, удержанием или допуском) / «не взята»."""
    rows, chosen = PK.top_rows(df), PK.choose_bases(df)[0]
    out = ["Десять первых основ сигнала по реестру разработки (точки S4 с хвостом `+dm63a63top3wNu+dv`, кроме `S4-H4-p40-m3-L-f0+mf100e50+uDN50`; порядок — `wr_t` убыванием, при равенстве больший Шарп):", ""]
    for i, (n, wr, sh, bad) in enumerate(rows, 1):
        mark = "ВЫБРАНА" if n in chosen else f"пропущена: несовместима с хвостом (поля {', '.join(bad)})" if bad else "совместима, не взята (три уже выбраны)"
        out.append(f"{i}. `{n}` — wr_t {wr:.3f} %, Шарп {sh:.3f} — {mark}")
    return out + ["", "Выбраны (хвост `+ch126a63top3wS50+dv`): " + "; ".join(f"`{n}`" for n in chosen) + "."]


def head_text(df, nodes):
    d = df[df["krug"] == 30]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 30 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"новых точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. "
            f"Узлов по перечню {len(nodes)}: 7 сочетаний карточки (только S4, основа S4w — открытие 112). Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут "
            "на одних данных, это потолок, честной половины нет (половины приведены справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 "
            "лет); мера и K — `mera_k`, `K_k`; цели напечатаны без дивидендов, у точек с `dv` рядом — те же точки без них.")


def notes_lines(df, ids):
    """Справочно, без условий карточки: лучшая по K_k точка каждого семейства, её разность доли прибыльных дней с S4w, выполнение условий на долю и на цели; не допущенные — причина."""
    out, nr = [], node_rows(df)
    for fam in FAMS:
        r = nr[nr["fam"] == fam].sort_values(["K_k", "num"]).iloc[0]
        gain, tg = r["wr_t"] - r["wr_base"], M.TARGETS[r["strat"]]
        if not r["admitted"]:
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(df.set_index('name').loc[r['name']])}.")
        else:
            ok = r["sharpe"] >= tg["sharpe"] and r["ret_k"] >= tg["ret"]
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %), Δприб {gain:+.2f} п. п. — условие «не меньше {MIN_GAIN} п. п.» " + ("выполнено" if gain >= MIN_GAIN - 1e-9 else "не выполнено")
                       + f"; Шарп {r['sharpe']:.3f} и доходность {r['ret_k']:.2f} % при целях {tg['sharpe']} и {tg['ret']} % — " + ("не ниже цели" if ok else "ниже цели") + ".")
    return out


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), stats30()
    nodes = [n for f in FAMS for n in G30.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 30
    ids, names = B30.make_ids(), own_names(df)
    named, dropped, over, none = select30(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands, show = list(named.values()), list(SHOW)
    out = ["# CEL_KRUG30 — круг 30, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "", "## Основы сигнала для ZA (Г63)", "", *bases_text(df), "",
           "## Кандидаты круга (только по разработке; S4w — основа, открытие 112)", "", B30.legend(ids, [*show, *cands]), ""]
    out += ["Правило выбора — умолчание У6 (различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); кандидат — допущенная точка с долей прибыльных дней выше S4w не меньше чем на 0,1 п. п., "
            "Шарпом и доходностью разработки не ниже цели S4; не открывается кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой точкой S4. Шесть показателей, отставания, "
            "половины, next, допуск, экспозиция, веса и волатильность (отношения и разность доли прибыльных дней — к S4w):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B30.blocks_of(by, ids, stats, [named[role]]) for b in (x, "")]
    out += DOC27.cand_text(named, dropped, over, none, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против S4w", "", B30.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G30.FAMILY_RU30[fam]} ({len(G30.family_nodes(fam))} узлов)", ""] + B30.family_blocks(by, ids, stats, fam) + [""]
    out += ["## Выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест, бумаго-дни S4w и точки", "", *C30.sections(ids, nodes, path_of, stats), ""]
    out += ["## Шарп и экспозиция по годам названных точек и основ (по сохранённым рядам)", "", *B30.year_blocks(by, ids, [*show, *cands], root, path_of), ""]
    out += ["## Из чего складывается доля прибыльных дней (основа и кандидаты; по сохранённым рядам разработки)", "", *DOC19.share_section(by, ids, [*show, *cands], path_of, stats), ""]
    out += ["## Правила и данные круга 30", "", *B30.RULES30, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug30.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug30.md"
    op = V.opened_pairs(30) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
