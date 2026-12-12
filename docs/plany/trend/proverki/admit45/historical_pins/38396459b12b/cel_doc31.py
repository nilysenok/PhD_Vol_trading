"""Т-009, Л63: генерация CEL_KRUG31.md из реестра (круги 1–31), `cel/vol_krug31.json`, `cel/grp_krug31.json`, текста `cel/vyvody_krug31.md` и сохранённых рядов. Кандидаты — по карточке («К воротам» круга 31, названо
до счёта): по одной лучшей по K_k допущенной точке на семейство (A1A, A1B — только S4) с условиями: доля прибыльных дней на разработке `wr_t` выше, чем у S4w (51,69 %), не меньше чем на 0,1 п. п.; Шарп разработки
и доходность (календарная шкала, `ret_k`) не ниже цели S4 (0,92 и 14,8 %); пара — с S3h. Порядок — умолчание У6 (`cel_doc14.order14`). Не открывается кандидат, у которого доля общих дней в позиции и корреляция
дневных рядов с уже открытой точкой S4 не меньше 0,99 каждая (`cel_doc14.overlap`): берётся следующий в семействе. Открытые точки — первые `OPENED_BEFORE[31]` строк `cel/vorota.csv`, у которых есть сохранённый
ряд (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`). Точки, не названные правилом, в выбор не входят. Отбор кандидатов — как в круге 30 (`cel_doc30.select30`), по узлам круга 31. Семейство AC (`kDN50`) не считалось
(остановка до счёта, см. `cel_sel31`)."""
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
import cel_doc30 as DOC30  # noqa: E402
import cel_doc31b as B31  # noqa: E402
import cel_doc31c as C31  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC31 = R.CEL.parent / "CEL_KRUG31.md"
VOL31 = R.CEL / "vol_krug31.json"
FAMS = list(G31.FAMILY_RU31)
MIN_GAIN = DOC19.MIN_GAIN
ROLES = [(f"S4 из {f}", "S4", f, True) for f in FAMS]
series_path, load_json, gains, reach_targets = DOC27.series_path, DOC27.load_json, DOC27.gains, DOC27.reach_targets
SHOW = (G31.S4W,)                                                                # основа — ряды и показатели «рядом»


def own_names(df):
    """Точки круга 31 (строки реестра: узлы и основы без дивидендов): их ряды — `cel/<имя>/`; S4w и точки прежних кругов — из `cel/<имя>/` либо `cel/otkr_razrabotka/<имя>/`."""
    return set(df.loc[df["krug"] == 31, "name"])


def node_rows(df):
    """Строки узлов семейств круга 31 с K_k по решётке круга 31: DataFrame (name, fam, strat, kk, K_k, cx, sharpe, ret_k, wr_t, wr_base, num, admitted, nsh); wr_base — `wr_t` S4w."""
    by, allp, out = df.set_index("name", drop=False), G31.all_by_name31(), []
    for fam in FAMS:
        for n in G31.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G31.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "strat": allp[n].strat, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "ret_k": float(r["ret_k"]),
                        "wr_t": float(r["wr_t"]), "wr_base": float(by.loc[G31.base_of(n), "wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def select31(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала, доля, корр.)], over {роль: (имя открытой, доля, корр.)}, none [роли без кандидата]). Правило — как `cel_doc30.select30`
    (узлы круга 31, `ROLES`, ряды `own_names`); ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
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


def stats31():
    """Статистика точек: прежние файлы (S4w и его основа без дивидендов; `_S4w` — пустые места основы) и `cel/vol_krug31.json` (точки круга 31)."""
    return {**DOC30.stats30(), **load_json(VOL31)}


def head_text(df, nodes):
    d = df[df["krug"] == 31]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 31 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"новых точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. "
            f"Узлов по перечню {len(nodes)}: 5 сочетаний карточки без AC (AC — `kDN50` — не считалось: остановка до счёта, см. «Правила и данные»), только S4, основа S4w — открытие 112. Имена семейств AA, AB, AC "
            "заняты кругом 6: `A1A`, `A1B`, `A1C`. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут "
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
    by, stats = df.set_index("name", drop=False), stats31()
    nodes = [n for f in FAMS for n in G31.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 31
    ids, names = B31.make_ids(), own_names(df)
    named, dropped, over, none = select31(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands, show = list(named.values()), list(SHOW)
    out = ["# CEL_KRUG31 — круг 31, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S4w — основа, открытие 112)", "", B31.legend(ids, [*show, *cands]), ""]
    out += ["Правило выбора — умолчание У6 (различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); кандидат — допущенная точка с долей прибыльных дней выше S4w не меньше чем на 0,1 п. п., "
            "Шарпом и доходностью разработки не ниже цели S4; не открывается кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой точкой S4. Шесть показателей, отставания, "
            "половины, next, допуск, экспозиция, веса и волатильность (отношения и разность доли прибыльных дней — к S4w):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B31.blocks_of(by, ids, stats, [named[role]]) for b in (x, "")]
    out += DOC27.cand_text(named, dropped, over, none, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против S4w", "", B31.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G31.FAMILY_RU31[fam]} ({len(G31.family_nodes(fam))} узлов)", ""] + B31.family_blocks(by, ids, stats, fam) + [""]
    out += ["## Выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест, бумаго-дни S4w и точки, группы «оба / полоса / канал»", "",
            *C31.sections(ids, nodes, path_of, stats, C31.load_groups()), ""]
    out += ["## Шарп и экспозиция по годам названных точек и основ (по сохранённым рядам)", "", *B31.year_blocks(by, ids, [*show, *cands], root, path_of), ""]
    out += ["## Из чего складывается доля прибыльных дней (основа и кандидаты; по сохранённым рядам разработки)", "", *DOC19.share_section(by, ids, [*show, *cands], path_of, stats), ""]
    out += ["## Правила и данные круга 31", "", *B31.RULES31, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug31.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug31.md"
    op = V.opened_pairs(31) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
