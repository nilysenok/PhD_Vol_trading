"""Т-009, Л70: генерация CEL_KRUG38.md из реестра (круги 1–38), `cel/vol_krug38.json`, текста `cel/vyvody_krug38.md` и сохранённых рядов. Кандидаты — по карточке («Круг 38», правило выбора, названо до счёта):
СНАЧАЛА условия — допущенная точка семейства (G8A, G8B, G8C — только S4) с долей прибыльных дней на разработке `wr_t` выше, чем у S4w (51,69 %), не меньше чем на 0,1 п. п. (51,79 %), И не ниже, чем у S4x (51,88 %);
Шарп разработки не ниже цели S4 (0,92) за весь период И в КАЖДОЙ половине (2015–2018, 2019–2021); доходность (календарная шкала, `ret_k`) не ниже 14,8 %; ЗАТЕМ лучшая по K_k среди прошедших условия (умолчание У6,
`cel_doc14.order14`); пара — с S3h. Не открывается кандидат, у которого доля общих дней в позиции и корреляция дневных рядов с уже открытой точкой S4 не меньше 0,99 каждая (`cel_doc14.overlap`): берётся следующий
в семействе. Открытые точки — первые `OPENED_BEFORE[38]` строк `cel/vorota.csv`, у которых есть сохранённый ряд (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`). Условия и отбор — как в круге 36 (`cel_doc36`)."""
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
import cel_doc34 as DOC34  # noqa: E402
import cel_doc37 as DOC37_OLD
import cel_doc38b as B38  # noqa: E402
import cel_doc38c as C38  # noqa: E402
import cel_grid38 as G38  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC38 = R.CEL.parent / "CEL_KRUG38.md"
VOL38 = R.CEL / "vol_krug38.json"
FAMS = list(G38.FAMILY_RU38)
MIN_GAIN = DOC19.MIN_GAIN
ROLES = [(f"S4 из {f}", "S4", f, True) for f in FAMS]
series_path, load_json, gains, reach_targets, share_ok = DOC27.series_path, DOC27.load_json, DOC27.gains, DOC27.reach_targets, DOC34.share_ok
SHOW = (G38.S4W, G38.S4X)                                                       # основы — ряды и показатели «рядом»


def halves_ok(rows):
    """Условие карточки: Шарп разработки не ниже цели своей стратегии в КАЖДОЙ половине (`sh1` — 2015–2018, `sh2` — 2019–2021)."""
    tg = rows["strat"].map(lambda s: M.TARGETS[s]["sharpe"])
    return rows[(rows["sh1"] >= tg) & (rows["sh2"] >= tg)]


def conditions(rows):
    """Допущенные точки, прошедшие все условия карточки (доля к S4w, доля не ниже S4x, цели Шарпа и доходности, Шарп в каждой половине)."""
    return halves_ok(share_ok(reach_targets(gains(rows))))


def own_names(df):
    """Точки круга 38 (строки реестра: узлы и основы без дивидендов): их ряды — `cel/<имя>/`; S4w, S4x и точки прежних кругов — из `cel/<имя>/` либо `cel/otkr_razrabotka/<имя>/`."""
    return set(df.loc[df["krug"] == 38, "name"])


def node_rows(df):
    """Строки узлов семейств круга 38 с K_k по решётке круга 38: DataFrame (name, fam, strat, kk, K_k, cx, sharpe, sh1, sh2, ret_k, wr_t, wr_base, wr_x, num, admitted, nsh); wr_base — `wr_t` S4w, wr_x — `wr_t` S4x."""
    by, allp, out = df.set_index("name", drop=False), G38.all_by_name38(), []
    for fam in FAMS:
        for n in G38.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G38.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "strat": allp[n].strat, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "sharpe": float(r["sharpe"]), "sh1": float(r["sharpe_h1"]), "sh2": float(r["sharpe_h2"]),
                        "ret_k": float(r["ret_k"]), "wr_t": float(r["wr_t"]), "wr_base": float(by.loc[G38.base_of(n), "wr_t"]), "wr_x": float(by.loc[G38.S4X, "wr_t"]), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out).assign(nsh=[-x["sharpe"] for x in out])


def select38(df, opened, root=R.CEL, ensure=None):
    """(named {роль: имя}, dropped [(отпавшая точка, роль, с чем совпала, доля, корр.)], over {роль: (имя открытой, доля, корр.)}, none [роли без кандидата]). Правило — как `cel_doc36.select36`: сначала условия
    (доля к S4w, доля не ниже S4x, цели Шарпа и доходности, Шарп в каждой половине), затем порядок У6 по K_k; ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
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
        rows = conditions(adm[(adm["strat"] == strat) & (adm["fam"] == fam)])
        for n in DOC14.order14(rows):
            if n == G38.CONTROL:
                none.append(role)
                break
            if n in opened_s4 or n in chosen:
                dropped.append((n, role, n if n in opened_s4 else "назван", 1.0, 1.0))
                continue
            hit, top = check(n)
            if hit is None:
                if n == G38.CONTROL:
                    none.append(role)
                    break
                named[role], over[role] = n, top
                chosen.append(n)
                break
            dropped.append((n, role, *hit))
        else:
            none.append(role)
    return named, dropped, over, none


def stats38():
    """Статистика точек: прежние файлы (S4w, S4x и основы без дивидендов; `_S4w` — пустые места основы) и `cel/vol_krug38.json` (точки круга 38)."""
    return {**DOC37_OLD.stats37(), **load_json(VOL38)}


def head_text(df, nodes):
    d = df[df["krug"] == 38]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 38 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"новых точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. "
            f"Узлов по перечню {len(nodes)}: 11 новых узлов и контроль карточки, только S4, основа круга S4x (открытие 120), условие на долю — к S4w (открытие 112) и не ниже S4x. Имена семейств GA, GB, GC заняты ранними кругами: `G7A`, `G7B`, `G7C`. "
            "Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены справочно; Шарп в каждой половине — условие кандидата). Шарп — избыточный, ставка — "
            "фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без дивидендов, у точек с `dv` рядом — те же точки без них.")


def notes_lines(df, ids):
    """Справочно, без условий карточки: лучшая по K_k точка каждого семейства, её разность доли прибыльных дней с S4w и с S4x, выполнение условий на долю, на цели и на половины; не допущенные — причина."""
    out, nr = [], node_rows(df)
    for fam in FAMS:
        r = nr[nr["fam"] == fam].sort_values(["K_k", "num"]).iloc[0]
        gain, gx, tg = r["wr_t"] - r["wr_base"], r["wr_t"] - r["wr_x"], M.TARGETS[r["strat"]]
        if not r["admitted"]:
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(df.set_index('name').loc[r['name']])}.")
        else:
            ok = r["sharpe"] >= tg["sharpe"] and r["ret_k"] >= tg["ret"]
            hv = min(r["sh1"], r["sh2"]) >= tg["sharpe"]
            out.append(f"- {fam}: лучшая по K_k точка {ids[r['name']]} ({DOC.pct(r['K_k'])} %), Δприб {gain:+.2f} п. п. к S4w — условие «не меньше {MIN_GAIN} п. п.» " + ("выполнено" if gain >= MIN_GAIN - 1e-9 else "не выполнено")
                       + f"; к S4x {gx:+.2f} п. п. — условие «не ниже S4x» " + ("выполнено" if gx >= -1e-9 else "не выполнено")
                       + f"; Шарп {r['sharpe']:.3f} и доходность {r['ret_k']:.2f} % при целях {tg['sharpe']} и {tg['ret']} % — " + ("не ниже цели" if ok else "ниже цели")
                       + f"; Шарп по половинам {r['sh1']:.3f} и {r['sh2']:.3f} — " + ("не ниже цели в обеих" if hv else "ниже цели хотя бы в одной") + ".")
    return out


def cand_text(named, dropped, over, none, ids, opened):
    """Текст кандидатов и пар (`cel_doc27.cand_text`); семейства без кандидата — со всеми условиями."""
    out = DOC27.cand_text(named, dropped, over, [], ids, opened)[:-1]
    return out + [f"- Семейство без кандидата: {r} (нет допущенной точки с долей прибыльных дней выше S4w не меньше чем на {MIN_GAIN} п. п. и не ниже S4x, Шарпом не ниже цели за весь период и в каждой половине, "
                  "доходностью не ниже цели, не совпадающей с открытой)." for r in none] + [""]


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), stats38()
    nodes = [n for f in FAMS for n in G38.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 38
    ids, names = B38.make_ids(), own_names(df)
    named, dropped, over, none = select38(df, opened, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands, show = list(named.values()), list(SHOW)
    out = ["# CEL_KRUG38 — круг 38, разработка 2015–2021 (Т-009; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S4w — основа условия, открытие 112; S4x — основа круга, открытие 120)", "", B38.legend(ids, [*show, *cands]), ""]
    out += ["Правило выбора — сначала условия: допущенная точка с долей прибыльных дней выше S4w не меньше чем на 0,1 п. п. (51,79 %) и не ниже S4x (51,88 %), Шарпом разработки не ниже цели S4 (0,92) за весь период "
            "и в каждой половине, доходностью не ниже 14,8 %; затем лучшая по K_k среди прошедших (умолчание У6: различие K_k меньше 0,5 п. п. — равенство; среди равных выше Шарп разработки); не открывается "
            "кандидат с долей общих дней ≥ 0,99 и корреляцией ≥ 0,99 с открытой точкой S4. Шесть показателей, отставания, половины, next, допуск, экспозиция, веса и волатильность (отношения и разность доли "
            "прибыльных дней — к S4w и к S4x):", ""]
    for role in named:
        out += [f"{role}: {ids[named[role]]}", ""] + [b for x in B38.blocks_of(by, ids, stats, [named[role]]) for b in (x, "")]
    out += cand_text(named, dropped, over, none, ids, opened) + notes_lines(df, ids)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: медианы по семействам против S4w", "", B38.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G38.FAMILY_RU38[fam]} ({len(G38.family_nodes(fam))} узла)", ""] + B38.family_blocks(by, ids, stats, fam) + [""]
    ref=by.loc[G38.CONTROL]
    comparisons=[[ids[n],f"{by.loc[n,'wr_t']-ref['wr_t']:+.3f}",f"{by.loc[n,'sharpe']-ref['sharpe']:+.3f}",f"{by.loc[n,'ret_k']-ref['ret_k']:+.2f}",f"{by.loc[n,'expo']-ref['expo']:+.2f}"] for n in nodes]
    out += ['## Разность с контролем wpa252 (п. п.)','',B38.block(['id','Δдни','ΔШ','Δдох','Δэксп'],comparisons),'']
    out += ['## Оба определения доли, без изменения отбора','',C38.definitions(by,ids,nodes,path_of),'']
    out += ["## Выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест, связь с S4x, бумаго-дни, убранные правилом, годы, выключенные сессии и пропуски", "", *C38.sections(ids, nodes, path_of, stats), ""]
    out += ["## Шарп и экспозиция по годам названных точек и основ (по сохранённым рядам)", "", *B38.year_blocks(by, ids, [*show, *cands], root, path_of), ""]
    out += ["## Из чего складывается доля прибыльных дней (основы и кандидаты; по сохранённым рядам разработки)", "", *DOC19.share_section(by, ids, [*show, *cands], path_of, stats), ""]
    out += ["## Правила и данные круга 38", "", *B38.RULES38, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug38.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug38.md"
    op = V.opened_pairs(38) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)

