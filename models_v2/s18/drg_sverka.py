"""RG (Ж-305 п. 1; `docs/zadaniya/2026-11-22_rg_paket.md`, раздел S): сверка арифметики Ж-304 по сохранённым рядам — своя реализация признака f и вкладов, затем сверка с `DRE/DX/DX_T2/T4/T5.csv` до 12 знаков.
Статус: сверка по сохранённым рядам, разведочная, на изученной истории (2198 дат t⁺); `data/fwd2`, `data/dre_fwd` не читаются; `dre_dx*` не импортируются (сверка — по их CSV). Ничего не обучает.
Читает ряды как `dre_hist` (`w15_eval.load`: rv = rck побитно, sha входов). Вклад группы в Δ % = 100·Σ(L_DRe − L_W9)/(n·Q_W9), n = 2198, Q_W9 — средняя потеря W9 по всем датам.
Публичное API: `compute(ps=None) -> dict` (сверки внутри, расхождение — SystemExit до записи); `texts(res) -> {имя: текст}`; `write(ps=None)` — отказ до записи, повторная запись иным содержимым — отказ; `check(ps=None) -> list` — только читает.
CLI: `python3 -W ignore -m models_v2.s18.drg_sverka --write | --check`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_eval as E

OUT, V = "docs/otchety/harj_struct/DRE", "drg-sverka-1"
NAMES = ("SVERKA_ZH304.md", "SVERKA_ZH304.csv")
REFS = {"t2": OUT + "/DX/DX_T2.csv", "t4": OUT + "/DX/DX_T4.csv", "t5": OUT + "/DX/DX_T5.csv", "hist": OUT + "/DRE_HIST_T1.csv"}
STATUS = "сверка по сохранённым рядам, разведочная, на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺), не тест и не кандидат"
LAB = ("RV_d низ", "RV_d сред", "RV_d верх", "мало истории", "нет RV_d")
DIRS = (("повышение (a>0)", 1), ("снижение (a<0)", -1))
MINH, N_DATES, REL, ABS = 60, 2198, 1e-11, 1e-15


def qlike(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def interp(h, p: float) -> float:
    """Квантиль p по отсортированной истории, линейная интерполяция (своя реализация; сверяется с np.quantile)."""
    s = np.sort(np.asarray(h, float))
    x = (len(s) - 1) * p
    lo = int(np.floor(x))
    return float(s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (x - lo))


def mask(d, tp, rv) -> list:
    """Метка f по каждой дате: история = RV пар с t⁺ строго до d; RV_d = RV пары с t⁺ = d. Равенство порогу — не «верх» (W9)."""
    pos, out = {t: k for k, t in enumerate(tp)}, []
    for i, di in enumerate(d):
        h, k = rv[np.asarray(tp < di)], pos.get(di)
        o = dict(i=i, nh=len(h), rvd=float("nan"), q1=float("nan"), q2=float("nan"), q2np=float("nan"), tie=False)
        if k is None or not np.isfinite(rv[k]):
            o["label"] = LAB[4]
        elif len(h) < MINH:
            o["label"], o["rvd"] = LAB[3], float(rv[k])
        else:
            v = float(rv[k])
            o.update(rvd=v, q1=interp(h, 1 / 3), q2=interp(h, 2 / 3), q2np=float(np.quantile(h, 2 / 3)))
            o["label"] = LAB[0] if v <= o["q1"] else (LAB[1] if v <= o["q2"] else LAB[2])
            o["tie"] = bool(v == o["q1"] or v == o["q2"])
        out.append(o)
    return out


def stats(c: dict, m) -> dict:
    nan, act = float("nan"), m & c["act"]
    mean = lambda v, s: float(np.mean(v[s])) if s.any() else nan  # noqa: E731
    gain = lambda L: 100.0 * float(np.sum((L - c["L0"])[m])) / (c["n"] * c["q0"])  # noqa: E731
    return dict(n=int(m.sum()), n_active=int(act.sum()), share_d_pos=mean(c["L0"] - c["Le"] > 0, m), share_d_pos_active=mean(c["L0"] - c["Le"] > 0, act),
                share_e_pos=mean(c["L0"] - c["Lr"] > 0, m), q_w9=mean(c["L0"], m), q_dre=mean(c["Le"], m), q_drr=mean(c["Lr"], m), contrib_dre=gain(c["Le"]), contrib_drr=gain(c["Lr"]),
                mean_abs_pct=mean(c["absa"], act), med_abs_pct=float(np.median(c["absa"][act])) if act.any() else nan)


def delta(c: dict, F) -> float:
    """Δ % сборки F к W9: 100·(Q_F − Q_W9)/Q_W9 по всем n датам."""
    return 100.0 * (float(np.mean(qlike(c["rv"], F))) - c["q0"]) / c["q0"]


def quintiles(c: dict) -> tuple:
    """Квинтили |a| среди всех активных дат (границы — собственные 0,2…0,8); клетка = квинтиль × направление. Возвращает (строки, номер квинтиля по датам, 0 у неактивных)."""
    ab = c["absa"][c["act"]]
    ed = [interp(ab, p) for p in (0.2, 0.4, 0.6, 0.8)]
    lo, hi = [float(ab.min())] + ed, ed + [float(ab.max())]
    q = np.array([1 + sum(e < v for e in ed) if a else 0 for v, a in zip(c["absa"], c["act"])])
    return [dict(quintile=k, direction=nm, lo_abs_pct=lo[k - 1], hi_abs_pct=hi[k - 1], **stats(c, (q == k) & (c["sg"] == s))) for k in range(1, 6) for nm, s in DIRS], q


def close(a: float, r: float) -> tuple:
    if np.isnan(a) and np.isnan(r):
        return True, 0.0
    e = abs(a - r)
    return (not np.isnan(a) and not np.isnan(r) and e <= REL * abs(r) + ABS), e / (abs(r) + ABS)


def tie_rows(name: str, mine: list, ref: pd.DataFrame, keys: list) -> tuple:
    """Сверка строк mine (dict) с ref (DataFrame) по колонкам keys до 12 знаков; возвращает (максимум относительного расхождения, число сравнений)."""
    worst, cnt = 0.0, 0
    for m, (_, r) in zip(mine, ref.iterrows()):
        for k in keys:
            ok, e = close(float(m[k]), float(r[k]))
            cnt, worst = cnt + 1, max(worst, e)
            if not ok:
                raise SystemExit("сверка %s: %s (%s) свой %.15g ≠ DX %.15g — стоп" % (name, k, r.iloc[0:2].tolist(), m[k], r[k]))
    return worst, cnt


def ties(res: dict, ref: dict) -> list:  # xtask: длинная — четыре сверки (DRE_HIST, T4, T5, T2) подряд, стоп при первом расхождении
    c, g, out = res["ctx"], res["groups"], []
    h = ref["hist"].set_index("base")
    for nm, x, key in (("delta_pct", c["dpct"], "delta_pct"), ("qlike_dre", c["q_e"], "qlike_dre"), ("qlike_base", c["q0"], "qlike_base")):
        ok, _ = close(x, float(h.loc[H.W9, key]))
        if float("%.12g" % x) != float(h.loc[H.W9, key]) and not ok:
            raise SystemExit("сверка с DRE_HIST_T1.csv: %s %.15g ≠ %.15g — стоп" % (nm, x, h.loc[H.W9, key]))
    out.append("DRE_HIST_T1.csv (база W9): Δ %, Q_DRe, Q_W9 совпали до 12 знач. цифр")
    f4 = ref["t4"][ref["t4"]["feature"] == "f"].reset_index(drop=True)
    if list(f4["value"]) != [v for v in LAB if g[v]["n"]]:
        raise SystemExit("сверка T4: набор значений признака f ≠ DX_T4.csv — стоп")
    w, k = tie_rows("T4 f", [g[v] for v in f4["value"]], f4, ["n", "n_active", "share_d_pos", "share_d_pos_active", "q_w9", "q_dre", "q_drr", "contrib_dre", "contrib_drr"])
    out.append("DX_T4.csv, признак f: %d значений в %d строках, макс. отн. расхождение %.2e" % (k, len(f4), w))
    f5 = ref["t5"][ref["t5"]["feature"] == "f"].iloc[0]
    for nm, x in (("delta_pct_off_to_w9", res["asm"]["A2"]), ("delta_pct_dre", c["dpct"])):
        ok, e = close(x, float(f5[nm]))
        if not ok:
            raise SystemExit("сверка T5 f: %s свой %.15g ≠ DX %.15g — стоп" % (nm, x, f5[nm]))
    if not close(res["asm"]["A1"], float(f4.loc[f4["value"] == LAB[2], "contrib_dre"].iloc[0]))[0]:
        raise SystemExit("сверка: сборка A1 ≠ вклад группы «верх» в DX_T4.csv — стоп")
    out.append("DX_T5.csv, строка f: A2 = delta_pct_off_to_w9, Δ % всего совпали; A1 = вклад «верх» в DX_T4.csv")
    t2 = ref["t2"]
    w, k = tie_rows("T2", res["t2"], t2, ["quintile", "lo_abs_pct", "hi_abs_pct", "n", "n_active", "mean_abs_pct", "med_abs_pct", "share_d_pos", "share_e_pos", "q_w9", "q_dre", "q_drr", "contrib_dre", "contrib_drr"])
    out.append("DX_T2.csv: %d значений в %d клетках, макс. отн. расхождение %.2e" % (k, len(t2), w))
    return out


def compute(ps: C.Paths | None = None) -> dict:  # xtask: длинная — чтение рядов, сверка QLIKE с оценщиком, маска, группы, сборки, квинтили и сверки до записи
    ps = ps or C.Paths(wave=E.WAVE)
    if not E.avail("DR", ps, C.read_cp(ps.ckpt)):
        raise SystemExit("нет ключа S.W15.DR.eval или каталога рядов DR — сверка не строится")
    inp = E.load("DR", ps)
    tp, d, rv = pd.DatetimeIndex(inp["tp"]), pd.DatetimeIndex(inp["d"]), np.asarray(inp["rv"], float)
    if len(tp) != N_DATES or str(tp[0].date()) != "2018-01-04" or str(tp[-1].date()) != "2026-11-10" or not np.isfinite(rv).all():
        raise SystemExit("D_M не та: нужны 2198 дат 2018-01-04…2026-11-10, rv конечный")
    F0, Fe, Fr = (np.asarray(inp["F"][k], float) for k in (H.W9, H.DRE, H.DRR))
    L0, Le, Lr = qlike(rv, F0), qlike(rv, Fe), qlike(rv, Fr)
    ls = T.losses(inp["rv"], inp["F"])
    dev = max(float(np.abs(x - np.asarray(ls[k])).max()) for x, k in ((L0, H.W9), (Le, H.DRE), (Lr, H.DRR)))
    if dev > 1e-13:
        raise SystemExit("свои QLIKE ≠ w1_eval_tab.losses: %.2e — стоп" % dev)
    a, sg = np.log(Fe / F0), np.sign(Fe - F0).astype(int)
    c = dict(n=len(tp), rv=rv, L0=L0, Le=Le, Lr=Lr, q0=float(L0.mean()), q_e=float(Le.mean()), sg=sg, act=sg != 0, absa=100.0 * np.abs(np.exp(a) - 1.0))
    c["dpct"] = 100.0 * (c["q_e"] - c["q0"]) / c["q0"]
    mk = mask(d, tp, rv)
    lab = np.array([o["label"] for o in mk], object)
    groups = {v: stats(c, lab == v) for v in LAB}
    if sum(g["n"] for g in groups.values()) != N_DATES or abs(sum(g["contrib_dre"] for g in groups.values()) - c["dpct"]) > 1e-10:
        raise SystemExit("тождество нарушено: Σ групп ≠ n или Σ вкладов ≠ Δ % всего — стоп")
    asm = dict(ALL=c["dpct"], A1=delta(c, np.where(lab == LAB[2], Fe, F0)), A2=delta(c, np.where(lab == LAB[1], F0, Fe)))
    for nm, v in (("A1", LAB[2]), ("A2", LAB[1])):
        if abs(asm[nm] - (groups[v]["contrib_dre"] if nm == "A1" else c["dpct"] - groups[v]["contrib_dre"])) > 1e-10:
            raise SystemExit("сборка %s ≠ тождеству по группам — стоп" % nm)
    t2, q5 = quintiles(c)
    res = dict(ctx=c, mk=mk, lab=lab, groups=groups, asm=asm, t2=t2, q5=q5, d=d, tp=tp, F=(F0, Fe, Fr), dev=dev, inputs=inp["inputs"], root=ps.root, qnp=max(abs(o["q2"] - o["q2np"]) for o in mk if o["q2"] == o["q2"]))
    res["ties"] = ties(res, {k: pd.read_csv(ps.root / p, comment="#") for k, p in REFS.items()})
    return res


def fm(x, k: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    s = "%.*f" % (k, x)
    return (s.lstrip("-") if float(s) == 0.0 else s).replace(".", ",").replace("-", "−")


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def csv_text(res: dict, base: str) -> str:
    c, (F0, Fe, Fr) = res["ctx"], res["F"]
    df = pd.DataFrame(dict(i=range(c["n"]), d=res["d"].strftime("%Y-%m-%d"), t_plus=res["tp"].strftime("%Y-%m-%d"), rv_d=[o["rvd"] for o in res["mk"]], n_hist=[o["nh"] for o in res["mk"]],
                           q_1_3=[o["q1"] for o in res["mk"]], q_2_3=[o["q2"] for o in res["mk"]], label_f=res["lab"], ln_a=np.log(Fe / F0), active=c["act"].astype(int),
                           abs_a_pct=c["absa"], quintile_abs_a=res["q5"], L_w9=c["L0"], L_dre=c["Le"], L_drr=c["Lr"]))
    return base + df.to_csv(index=False, lineterminator="\n", float_format="%.12g")


def sec_asm(res: dict) -> list:
    g, A, c = res["groups"], res["asm"], res["ctx"]
    lo, hi, md = g[LAB[0]]["contrib_dre"], g[LAB[2]]["contrib_dre"], g[LAB[1]]["contrib_dre"]
    rows = [("DRe везде (постоянная)", fm(A["ALL"], 6), "Δ % всего"), ("A1: DRe только в «верх», иначе W9", fm(A["A1"], 6), "= вклад группы «RV_d верх» (DX_T4, f)"),
            ("A2: выключена только «сред» (W9), низ и верх — DRe", fm(A["A2"], 6), "= delta_pct_off_to_w9 строки f в DX_T5"), ("сумма вкладов «низ» + «верх»", fm(lo + hi, 6), "без групп «мало истории», «нет RV_d»")]
    return ["## 2. Гипотетические сборки (по рядам F, Δ % к W9)", ""] + table(["сборка", "Δ % к W9", "что это"], rows) + ["",
            "- **%s %%** — вклад одной группы «RV_d верх» = сборка A1 (DRe только в верхней трети, остальное W9); Δ %% верхней трети отдельно = %s (минус — улучшение), это на %s п.п. ниже постоянной DRe (%s %%)." % (fm(hi), fm(hi), fm(abs(A["A1"] - A["ALL"])), fm(A["ALL"])),
            "- **%s %%** — Δ %% сборки A2, где W9 стоит только в средней трети: Δ %% всего %s − вклад средней %s = %s. Это строка f файла DX_T5.csv (группа «RV_d сред», колонка delta_pct_off_to_w9), **не** правило «только верхняя треть»." % (fm(A["A2"]), fm(A["ALL"]), fm(md), fm(A["A2"])),
            "- **%s %%** (число из ответа по Ж-304, приписанное верхней трети) — то же число, что %s, округлённое до двух знаков; оно равно сумме вкладов «низ» + «верх» (%s) плюс групп «мало истории», «нет RV_d» (%s)." % (fm(A["A2"], 2), fm(A["A2"], 3), fm(lo + hi, 6), fm(g[LAB[3]]["contrib_dre"] + g[LAB[4]]["contrib_dre"], 6)),
            "- Знаменатель всех вкладов: n = %d (все даты), Q_W9 = %s (средняя потеря W9 по всем датам); Σ вкладов групп = %s п.п. = Δ %% всего (%s)." % (c["n"], fm(c["q0"], 12), fm(sum(x["contrib_dre"] for x in g.values()), 6), fm(c["dpct"], 6)), ""]


def sec_missing(res: dict) -> list:
    mk, d, tp, rows = res["mk"], res["d"], res["tp"], []
    for o in mk:
        if o["label"] not in LAB[3:]:
            continue
        i = o["i"]
        if o["label"] == LAB[4]:
            nb = tp[tp < d[i]]
            why = ("в ряду t⁺ нет даты d (RV сессии d отсутствует; пары с t⁺ = d нет): между t⁺ %s и %s" % (nb[-1].date() if len(nb) else "—", tp[tp > d[i]][0].date()) if len(nb)
                   else "d раньше первой даты цели %s: пары с t⁺ = d в 2198 датах нет" % tp[0].date())
        else:
            why = "история (t⁺ < d) = %d значений < %d" % (o["nh"], MINH)
        rows.append((str(d[i].date()), str(tp[i].date()), o["label"], o["nh"], fm(o["rvd"], 6), why))
    nm, nn = sum(r[2] == LAB[3] for r in rows), sum(r[2] == LAB[4] for r in rows)
    return ["## 3. Даты вне трёх третей (%d): %d «мало истории» и %d «нет RV_d»" % (len(rows), nm, nn), "",
            "Вклад в Δ %% (п.п.): «мало истории» %s, «нет RV_d» %s. Эти даты в таблице трёх третей не видны, но входят в n = %d и в Σ вкладов." % (fm(res["groups"][LAB[3]]["contrib_dre"], 6), fm(res["groups"][LAB[4]]["contrib_dre"], 6), res["ctx"]["n"]), ""] + table(["d", "t⁺ пары", "метка", "значений истории", "RV_d", "почему"], rows) + [""]


def sec_t2(res: dict) -> list:
    c, t2 = res["ctx"], res["t2"]
    top = [r for r in t2 if r["quintile"] == 5]
    up, dn = top[0], top[1]
    nup = int(((c["sg"] > 0)).sum())
    n5, nact = up["n"] + dn["n"], int(c["act"].sum())
    res["t2s"] = dict(n5=n5, n5up=up["n"], n5dn=dn["n"], nup=nup, nact=nact)
    rows = [(r["quintile"], r["direction"], fm(r["lo_abs_pct"]), fm(r["hi_abs_pct"]), r["n"], fm(r["contrib_dre"]), fm(r["contrib_drr"])) for r in t2]
    return ["## 4. T2: квинтили |a| среди всех активных дат", ""] + table(["квинтиль", "направление", "от \\|a\\|, %", "до \\|a\\|, %", "дат", "вклад DRe, п.п.", "вклад DRr, п.п."], rows) + ["",
            "- Совокупность: все %d активных дат (повышения и снижения вместе); границы квинтилей |a| считаются по ней." % nact,
            "- Верхний квинтиль: %d дат (%s %% активных), из них %d повышений и %d снижений." % (n5, fm(100.0 * n5 / nact, 1), up["n"], dn["n"]),
            "- %d из %d повышений = %s %% всех повышений (не 20 %% повышений); доля повышений внутри верхнего квинтиля — %d/%d = %s %%." % (up["n"], nup, fm(100.0 * up["n"] / nup, 1), up["n"], n5, fm(100.0 * up["n"] / n5, 1)),
            "- Двадцать процентов повышений по размеру — это %d дат из %d." % (round(0.2 * nup), nup), ""]


def sec_fix(res: dict) -> list:
    A, g, t = res["asm"], res["groups"], res["t2s"]
    return ["## 5. Поправка к ответу владельцу по Ж-304", "",
            "Что было сказано неверно (пересказ координатора в ответе владельцу, не таблицы):", "",
            "1. Число %s %% приписано правилу «DRe только в верхней трети». Верно: правило даёт %s %% (A1; вклад группы «RV_d верх», %d дат); число %s %% — Δ %% при выключении DRe только в средней трети (A2; DX_T5.csv, строка f, группа «RV_d сред»; %d дат) — это другая сборка." % (fm(A["A2"], 2), fm(A["A1"]), g[LAB[2]]["n"], fm(A["A2"]), g[LAB[1]]["n"]),
            "2. «Пятая часть самых крупных повышений» — неверно. Верно: верхний квинтиль |a| среди всех %d активных дат — %d дат, из них %d повышений (%s %% от %d повышений) и %d снижений." % (t["nact"], t["n5"], t["n5up"], fm(100.0 * t["n5up"] / t["nup"], 1), t["nup"], t["n5dn"]),
            "", "Причина: пересказ в ответе, а не таблицы. Подписи в `DX_REPORT.md` и в таблицах верны (T2 — квинтили |a| среди активных дат; T5 — группа «RV_d сред»); файлы разбора Ж-304 не менялись.",
            "Следствие для пилота RG: ориентир «верх только» — %s %% (разведочный потолок: правило выбрано после просмотра, на изученной истории), а не %s %%." % (fm(A["A1"]), fm(A["A2"], 2)), ""]


def texts(res: dict) -> dict:
    root = Path(res["root"])
    code = "drg_sverka=%s; w15_eval=%s" % (E.sha_text("drg_sverka.py"), E.sha_text("w15_eval.py"))
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()) if "W15-DR" in kv[0] or "rck" in kv[0] or "REG" in kv[0])
    ins += "; " + "; ".join("%s=%s" % (p, C.sha(root / p)) for p in REFS.values())
    base = "# %s · %%s · статус: %s\n# код sha256: %s\n# входы sha256: %s\n" % (V, STATUS, code, ins)
    c = res["ctx"]
    md = ["# Сверка арифметики Ж-304 (раздел S пилота RG, Ж-305 п. 1)", "", "Статус: %s." % STATUS, "", "Версия: %s · код sha256: %s" % (V, code), "", "Входы sha256: %s" % ins, "",
          "Сверки с DX_T2/T4/T5, DRE_HIST_T1: " + "; ".join(res["ties"]) + ".", "Свои QLIKE = `w1_eval_tab.losses`: макс. |разность| %.2e; порог 2/3 своей интерполяции = `np.quantile`: макс. |разность| %.2e; дат с равенством порогу: %d." % (res["dev"], res["qnp"], sum(o["tie"] for o in res["mk"])),
          "", "## 1. Маска признака f (терциль RV_d по датам строго до d, ≥ %d значений, иначе «мало истории»; пропуск RV_d → «нет RV_d»)" % MINH, ""]
    rows = [(v, g["n"], g["n_active"], fm(g["q_w9"], 4), fm(g["q_dre"], 4), fm(g["q_drr"], 4), fm(g["contrib_dre"]), fm(g["contrib_drr"])) for v, g in res["groups"].items()]
    md += table(["группа", "дат", "активных", "Q W9", "Q DRe", "Q DRr", "вклад DRe, п.п.", "вклад DRr, п.п."], rows)
    md += ["", "Σ дат = %d; Σ вкладов DRe = %s п.п. = Δ %% всего (%s); n = %d, Q_W9 = %s. Маска по каждой дате — `SVERKA_ZH304.csv`." % (sum(g["n"] for g in res["groups"].values()), fm(sum(g["contrib_dre"] for g in res["groups"].values()), 6), fm(c["dpct"], 6), c["n"], fm(c["q0"], 12)), ""]
    md += sec_asm(res) + sec_missing(res) + sec_t2(res) + sec_fix(res)
    return {NAMES[0]: "\n".join(md) + "\n", NAMES[1]: csv_text(res, base % NAMES[1])}


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def write(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    tx, d = texts(res), ps.root / OUT / "RG"
    stale = [n for n, s in tx.items() if (d / n).exists() and (d / n).read_text(encoding="utf-8") != s]
    if stale or _hashes(ps) != before:
        raise SystemExit("файл уже есть с иным содержимым: %s — повторная запись отказана до записи" % ", ".join(stale) if stale else "CHECKPOINT/ALL_TRIALS изменились — отказ до записи")
    for n, s in tx.items():
        if not (d / n).exists():
            (d / (n + ".tmp")).write_text(s, encoding="utf-8")
            (d / (n + ".tmp")).replace(d / n)
    return res


def check(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    bad = []
    for n, s in texts(res).items():
        p = ps.root / OUT / "RG" / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из сохранённых рядов" % n)
    return bad + ([] if _hashes(ps) == before else ["CHECKPOINT/ALL_TRIALS изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        res = write()
        print("записано: %s; сверки: %s" % (", ".join(NAMES), "; ".join(res["ties"])))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: SVERKA_ZH304.md/.csv = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
