"""T2S7: отчёты S7_DEV.md и S7_FULL.md — генератор; числа только из рядов, мет, `decisions.json`, `USTOJ.csv`, `BOOT.csv` и реестра (№ 125). Время и sha кода расчёта — из записи реестра (№ 230 а).

python3 -W ignore -m models_v2.gl3v.t2s7.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N и счётчики — по строкам `T2S7.*` реестра (класс № 178/215).
"""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t2s5 import lad, rep
from models_v2.gl3v.t2s7 import dec, spec as S, ustoj
from models_v2.gl3v.t2ust import calc as ucalc

PATH = {"dev": S.DOC / "S7_DEV.md", "full": S.DOC / "S7_FULL.md"}
YEARS = tuple(range(2017, 2026))
C = S.C
NAMES = {"A1": "A1 эффект D1 ≥ порога", "A2": "A2 лет лучше ≥ 4 из 5", "A3": "A3 лучше на каждом зерне", "A4": "A4 бумаг лучше ≥ 12 из 17", "A5": "A5 DM p ≤ 0,10", "A6": "A6 доля тикер-лет вне [0,5; 2] не выше +2 п.п. и деревьев < 10 не больше", "A7": "A7 QLIKE 2020 не хуже +5 %"}


def inputs_sha() -> str:
    files = sorted(p for p in S.OUT.glob("T2S7.*") if p.is_file() and p.suffix in (".parquet", ".json")) + list(S.BASE_FILES) + [S.KC_FILE, S.KC_META, S.CARD]
    return reg.sha_files(files + [p for p in (C.decisions, ustoj.PATH, ustoj.BOOT) if p.exists()])[:16]


def code_line() -> str:
    """sha кода ряда и время — из записи расчёта в реестре (не из текущего кода, № 230 а)."""
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["id"].count(".") == 1 and r["id"] != f"{S.PREFIX}.CARD"]
    return "; ".join(f"`{r['id'].split('.')[1]}` {r['code_sha'][:10]} {r['time'][5:16]}" for r in rows)


def verdict(d: dict) -> str:
    if d["accepted"]:
        return "принята: A1–A7 выполнены"
    return "не принята: " + "; ".join(NAMES[a] for a, ok in d["A"]["A"].items() if not ok)


def a_cells(d: dict) -> list:
    A = d["A"]
    return [f"{A['gain_pct']:+.3f} (порог {A['thr']:.3f})", f"{A['years_better']} из 5", " / ".join(f"{g:+.2f}" for g in A["seeds_gain"]), f"{A['tickers_better']} из 17", f"{A['p_nw1']:.3f}",
            f"{A['out_new'] - A['out_prev']:+.2f} п.п.; деревьев < 10: {A['trees_lt10_new']} (база {A['trees_lt10_prev']})", f"{A['q2020_ratio']:.3f}"]


def r2_text(d: dict) -> str:
    r = d["r2"]
    return (f"{'выполнено' if r['pass'] else 'не выполнено'}: эффект {r['gain_pct']:+.3f} %, лет лучше {r['years_better']}, худший год {r['worst_year_pct']:+.2f} %, бумаг лучше {r['tickers_better']}, "
            f"p {r['dm_nw_p1']:.3f}, зёрна {'все лучше' if r['seeds_all_better'] else 'не все'}")


def base_dev_m17() -> float:
    raw = sel.raw_frames([[p] for p in C.base_dev], C.h)
    return sel.m17_pair(raw, sel.final_frames(raw, C.base_kl, C.base_label, C.h), C.h, "dev")["M17"]


def kc1_dev_m17() -> float:
    raw = sel.raw_frames([[S.KC_FILE]], C.h)
    return sel.m17_pair(raw, sel.final_frames(raw, "KL0", C.rec_label, C.h), C.h, "dev")["M17"]


def stability_rows(t: pd.DataFrame, b: pd.DataFrame, cx: dict, acc: set) -> list:
    out = []
    for k in t.index:
        pb = f"{b.loc[k, 'p_ge_goal']:.4f}" if k in b.index else "full не считался"
        lv = cx[k]["leaves_model"] * cx[k]["seeds"]
        out.append([{"Kc1": "T2S4.Kc, одно зерно (рекомендованная)", "Kc3": "база: спецификация Kc, три зерна"}.get(k, C.rid(k) + (" (принята)" if k in acc else " (не принята)")), int(t.loc[k, "n_seeds"]), t.loc[k, "kl"], f(t.loc[k, "m17_dev"]),
                    f"{lv:.0f}", f"{t.loc[k, 'u1']:.3f}", f"{t.loc[k, 'u2']:.3f} ({int(t.loc[k, 'u2_year'])})", f"{t.loc[k, 'u3']:.3f}", f"{t.loc[k, 'u4']:.3f}", pb])
    return out


def complexity_of(k: str) -> dict:
    return lad.complexity(C, {"Kc1": "REC", "Kc3": "B"}.get(k, k))


def stability_block(acc: set) -> list:
    if not ustoj.PATH.exists():
        return ["Показатели устойчивости (`USTOJ.csv`, `BOOT.csv`) ещё не считались.", ""]
    t, b = ustoj.table(), ustoj.boot_table()
    cx = {k: complexity_of(k) for k in t.index}
    return ["Показатели устойчивости — справка, не критерий (карточка, разд. 4): десять независимых наборов зёрен на версию, dev; бутстрап по датам — только база и принятые (full — только принятым).", ""] + \
        tab(["версия", "зёрен", "КЛ", "М17 dev (среднее по 10 наборам)", "листьев всех деревьев", "u1, разброс по наборам зёрен, %", "u2, худший год dev (год)", "u3, хвост бумаг", "u4, сдвиг переоценки 1 мес., %",
             f"P(М17 full ≥ {S.GOAL:.3f}), бутстрап"], stability_rows(t, b, cx, acc)) + [""]


def dev_text() -> list:
    reg_n, res_n = rep.counts(S.PREFIX)
    st, base = dec.status(C), base_dev_m17()
    acc = {r["id"] for r in st if r["status"] == "принята"}
    out = ["# S7_DEV — XGBoost h22: ES-потолок как улучшение против `T2S4.Kc`, dev 2017–2021", "",
           f"Статус: исследовательский результат (потолок). Карточка `S7_CARD.md`, регистрация до счёта; строки реестра `T2S7.*`: reg {reg_n}, res {res_n}. Правило принятия — A1–A7 (`t2.rule.compare`, карточка C1 разд. 4.2, порог A1 {S.THR:.1f} %) "
           f"на строгом dev (t⁺ ≤ 31.12.2021, (70)) против базы — спецификации `T2S4.Kc` на тех же зёрнах 42–44 (ряды `T2S4.D3`; у зерна 42 побитно = `T2S4.Kc`, `run control`); зёрна усредняются по (61); КЛ — по (24) на собственном ряде каждой версии (37). "
           f"Правило R2 (LightGBM) печатается справкой и в решение не входит. Критерии, таргеты, выборка не менялись (Ж-323 п. 8). Снимок входов `{inputs_sha()}`. Запись расчёта (id, sha кода из реестра, время): {code_line()}.", "",
           f"М17 dev базы (три зерна, КЛ0) {f(base)}; `T2S4.Kc` (зерно 42) {f(kc1_dev_m17())}.", ""]
    rows = []
    for r in st:
        d = r.get("decision")
        if d is None:
            rows.append([C.rid(r["id"]), C.cand[r["id"]][1]] + ["—"] * 11 + [r["status"]])
            continue
        rows.append([C.rid(r["id"]), C.cand[r["id"]][1], d["pick"], f(d["dev"]["M17"]), f"{100 * (d['dev']['M17'] / d['base_dev']['M17'] - 1):+.3f}"] + a_cells(d) + [verdict(d), r2_text(d)])
    out += tab(["версия", "что", "КЛ (выбор на своём ряде)", "М17 dev", "М17 dev против базы, %", "A1 эффект D1, % (порог)", "A2 лет лучше", "A3 эффект по зёрнам 42 / 43 / 44, %", "A4 бумаг лучше", "A5 p DM (NW, односторонний)",
                "A6 доля тикер-лет вне [0,5; 2] и деревья", "A7 QLIKE 2020 / база", "вердикт A1–A7", "справка: R2 LightGBM"], rows) + [""]
    yr = [[C.rid(r["id"])] + [f"{r['decision']['A']['year_gain'][str(y)]:+.2f}" for y in YEARS[:5]] for r in st if "decision" in r]
    if yr:
        out += ["Эффект D1 по годам dev против базы, % (плюс — кандидат лучше):", ""] + tab(["версия"] + [str(y) for y in YEARS[:5]], yr) + [""]
    w = dec.winner(C)
    out += [f"Принятых по A1–A7: {', '.join(C.rid(k) for k in sorted(acc, key=S.ORDER.index)) or 'нет'}. " + (f"Принятая версия (по порядку простоты, `rule.choose`): `{C.rid(w)}`. " if w else "Улучшения по правилу нет: `T2S4.Kc` остаётся рекомендованной и точной (92); full не считался. ") +
            "Сетка объявлена до счёта: ES-потолок 80 и 120 (ES при потолке 51 выбирал потолок на всех шагах); оба кандидата считались независимо, лестницы нет.", ""]
    return out + stability_block(acc)


def version(k: str) -> dict:
    """Строка версии на full: `REC` (Kc, одно зерно), `B` (база, три зерна) или принятый кандидат."""
    if k == "REC":
        raw = sel.raw_frames([[S.KC_FILE]], C.h)
        fin, pick = sel.final_frames(raw, "KL0", C.rec_label, C.h), "KL0"
    elif k == "B":
        raw, fin, pick = lad.base_raw(C, "full"), lad.base_fin(C, "full"), C.base_kl
    else:
        raw, fin, pick = dec.raw_of(C, k, "full"), dec.fin_of(C, k, "full"), dec.dec(C)[k]["pick"]
    L = evalu.pair_L(raw, fin)
    Q = ucalc.q_by_ticker(L, "a", YEARS)
    return {"pick": pick, "full": sel.m17_pair(raw, fin, C.h, "full")["M17"], "dev": sel.m17_pair(raw, fin, C.h, "dev")["M17"], "years": rep.by_year(raw, fin), "all": ucalc.mean_without(Q, None),
            "nohydr": ucalc.mean_without(Q, "HYDR"), "cx": lad.complexity(C, k)}


def full_text() -> list:
    acc = [k for k in S.ORDER if k in dec.dec(C) and dec.dec(C)[k]["accepted"]]
    head = ["# S7_FULL — XGBoost h22: ES-потолок как улучшение против `T2S4.Kc`, full 2017–2025", ""]
    if not acc:
        return head + [f"Статус: исследовательский результат (потолок). Принятых по A1–A7 на dev кандидатов нет (`S7_DEV.md`): по правилу (70) full не считался; `T2S4.Kc` остаётся рекомендованной и точной, цель {C.goal:.3f}. "
                       "Число full потолка 80 в `T2/S6/S6_DX.md` (DX4, зёрна 42–46) — диагностика «просмотр» (71), не результат этого листа и не основание принятия. "
                       f"Снимок входов `{inputs_sha()}`. Запись расчёта: {code_line()}.", ""]
    ids = ["REC", "B"] + acc
    V, g = {k: version(k) for k in ids}, C.goal
    lab = lambda k: "T2S4.Kc, одно зерно (рекомендованная)" if k == "REC" else ("база: спецификация Kc, три зерна" if k == "B" else C.rid(k))  # noqa: E731
    out = head + [f"Статус: исследовательский результат (потолок). М17 full — только принятых по A1–A7 на dev (70) и сравнение с `T2S4.Kc` (рекомендованная; база — тот же дизайн на трёх зёрнах); КЛ каждой версии выбрана на её ряде по dev. Цель {g:.3f}. "
                  f"Снимок входов `{inputs_sha()}`. Не принятые на full не считались. Запись расчёта: {code_line()}.", ""]
    out += tab(["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in YEARS],
               [[lab(k), V[k]["pick"], f(V[k]["full"]), f"{g:.3f}", f"{100 * (g - V[k]['full']) / g:+.1f}", "да" if V[k]["full"] <= g else "нет", f(V[k]["dev"])] + [f(V[k]["years"][y], 3) for y in YEARS] for k in ids]) + [""]
    out += ["Сложность (43), (88): параметры = число листьев всех деревьев модели (среднее по моделям якорей и зёрен); время — медиана по моделям ряда и прогноз SBER за год, `n_jobs = 2` у новых рядов (порядок величин):", ""]
    out += tab(["версия", "входы", "деревья ср. (мин–макс)", "листьев на модель (мин–макс)", "листьев всех деревьев", "моделей за 2017–2025", "зёрна", "время обучения модели, с", "время прогноза SBER за год, с", "М17 dev"],
               [[lab(k), (cx := V[k]["cx"])["features"], f"{cx['trees_mean']:.1f} ({cx['trees_min']}–{cx['trees_max']})", f"{cx['leaves_model']:.0f} ({cx['leaves_min']}–{cx['leaves_max']})", f"{cx['leaves_model'] * cx['seeds']:.0f}",
                 cx["n_models"], cx["seeds"], f"{cx['fit_sec']:.3f}", "—" if cx["pred_sec"] is None else f"{cx['pred_sec']:.4f}", f(V[k]["dev"])] for k in ids]) + [""]
    out += ["М17 full и М17 full без HYDR (диагностика (45), просмотр (71)):", ""]
    out += tab(["версия", "М17 full (17 бумаг)", "М17 full без HYDR", "цель достигнута (17)", "без HYDR"], [[lab(k), f(V[k]["all"]), f(V[k]["nohydr"]), "да" if V[k]["all"] <= g else "нет", "да" if V[k]["nohydr"] <= g else "нет"] for k in ids]) + [""]
    out += stability_block(set(acc))
    w = dec.winner(C)
    r = V[w]
    out += [f"**Принятая версия (улучшение по A1–A7): `{C.rid(w)}`: М17 full {r['full']:.4f} при цели {g:.3f}; `T2S4.Kc` — {V['REC']['full']:.4f}.** Версия имеет {r['cx']['leaves_model']:.0f} листьев на модель против {V['REC']['cx']['leaves_model']:.0f} у `T2S4.Kc` и "
            f"{r['cx']['seeds']} зёрна против {V['REC']['cx']['seeds']}: точная (92) — по М17 dev; простая рекомендованная по (42)/(43) остаётся `T2S4.Kc`, пока владелец не решит иначе. Точная версия FIX и манифесты не правятся (Ж-322); переиздание FIX — дело дирижёра.", ""]
    return out


def build(scope: str) -> list:
    return {"dev": dev_text, "full": full_text}[scope]()


def main(a: list) -> int:
    return rep.main(a, PATH, build, "python3 -m models_v2.gl3v.t2s7.report --write|--check dev|full")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
