"""T2S6: отчёты S6_DEV.md, S6_FULL.md и S6_DX.md — генератор; числа только из рядов, мет, `decisions.json`, `USTOJ.csv`, `DX_*.csv` и реестра (№ 125). Время и sha кода расчёта — из записи реестра (№ 230 а).

python3 -W ignore -m models_v2.gl3v.t2s6.report --write|--check dev|full|dx    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N и счётчики — по строкам `T2S6.*` реестра (класс № 178/215).
"""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.common import m17, reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab, verdict
from models_v2.gl3v.t2s5 import lad, rep
from models_v2.gl3v.t2s6 import chain, dx, dxrep, spec as S, ustoj
from models_v2.gl3v.t2ust import calc as ucalc

PATH = {"dev": S.DOC / "S6_DEV.md", "full": S.DOC / "S6_FULL.md", "dx": S.DOC / "S6_DX.md"}
YEARS = tuple(range(2017, 2026))
C = S.C


def inputs_sha() -> str:
    files = sorted(p for p in S.OUT.glob("T2S6.*") if p.is_file() and p.suffix in (".parquet", ".json")) + [S.KC_FILE, S.KC_META, S.CARD]
    files += [p for p in (C.decisions, ustoj.PATH, *dx.PATH.values()) if p.exists()]
    return reg.sha_files(files)[:16]


def what(k: str, d: dict) -> str:
    if k in C.cand:
        return C.cand[k][1]
    return "сочетание вершин (" + ", ".join(f"{x}={v}" for x, v in (d.get("tips") or {}).items()) + ")"


def code_line() -> str:
    """sha кода ряда и время — из записи расчёта в реестре (не из текущего кода, № 230 а)."""
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PREFIX + ".") and r["id"].count(".") == 1 and r["id"] != f"{S.PREFIX}.CARD"]
    return "; ".join(f"`{r['id'].split('.')[1]}` {r['code_sha'][:10]} {r['time'][5:16]}" for r in rows)


def dev_rows(base_m17: float) -> list:
    out = [[C.base_label, "база решений и действующая рекомендованная: " + rep.cfg_text(C.base_cfg.__dict__), C.base_kl, f(base_m17), "—", "—", "—", "—", "—", "наиболее точная и рекомендованная (92)"]]
    for r in chain.status(C):
        d = r.get("decision")
        if d is None:
            out.append([f"{S.PREFIX}.{r['id']}", C.cand[r["id"]][1] if r["id"] in C.cand else "—", "—", "—", "—", "—", "—", "—", "—", r["status"]])
            continue
        n, st, k0 = d["ni"], d["steady"], d.get("kl0")
        out.append([C.rid(r["id"]), what(r["id"], d), d["pick"], f(d["dev"]["M17"]), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}", st["years_not_worse"], st["tickers_not_worse"],
                    f"{k0['loss_pct']:+.3f} / {k0['upper90_pct']:+.3f}" if k0 else "КЛ0 выбрана", verdict(d) if d["cfg"].get("cal") != "KL3r" else cal_verdict(d)])
    return out


def cal_verdict(d: dict) -> str:
    """Версия с рамкой КЛ3r: принятие по (24) на dev и затем (42)."""
    r = d["cal_rows"][0]
    a24 = f"(24): снижение М17 {r['rel_pct']:+.2f} % при пороге ≥ 0,5; лет лучше {r['years_better']} из 5; p DM {r['dm_p1']:.3f}; " + ("КЛ3r принята" if d["pick"] == "KL3r" else "КЛ3r не принята — КЛ0")
    return a24 + "; " + ("принята (а и б)" if d["accepted"] else "не принята" + ("" if d["pick"] != "KL3r" else ": " + verdict(d).removeprefix("не принята: ")))


def us_table() -> pd.DataFrame | None:
    return ustoj.table() if ustoj.PATH.exists() else None


def pareto(rows: dict) -> set:
    """Граница Парето по паре (М17 dev, листья всех деревьев) (88): версия не доминируется другой (не хуже по обеим и строго лучше хотя бы по одной)."""
    return {k for k, (a, b) in rows.items() if not any((a2 <= a and b2 <= b) and (a2 < a or b2 < b) for k2, (a2, b2) in rows.items() if k2 != k)}


def stability_block(ids: list, dev_m17: dict, cx: dict) -> list:
    t = us_table()
    if t is None:
        return ["Показатели устойчивости (`USTOJ.csv`) ещё не считались."]
    par = pareto({k: (dev_m17[k], cx[k]["leaves_model"] * cx[k]["seeds"]) for k in ids})
    out = tab(["версия", "зёрен", "КЛ", "М17 dev (среднее по 10 наборам)", "листьев всех деревьев", "u1, разброс по наборам зёрен, %", "u2, худший год dev (год)", "u3, хвост бумаг", "u4, сдвиг переоценки 1 мес., %", "граница Парето (М17 dev, листья)"],
              [[C.base_label if k == "REC" else C.rid(k), int(t.loc[k, "n_seeds"]), t.loc[k, "kl"], f(t.loc[k, "m17_dev"]), f"{cx[k]['leaves_model'] * cx[k]['seeds']:.0f}", f"{t.loc[k, 'u1']:.3f}", f"{t.loc[k, 'u2']:.3f} ({int(t.loc[k, 'u2_year'])})",
                f"{t.loc[k, 'u3']:.3f}", f"{t.loc[k, 'u4']:.3f}", "да" if k in par else "нет"] for k in ids])
    return out


def dev_text() -> list:
    reg_n, res_n = rep.counts(S.PREFIX)
    base = sel.m17_pair(lad.dev_part(lad.base_raw(C)), lad.dev_part(lad.base_fin(C)), C.h, "dev")["M17"]
    out = ["# S6_DEV — XGBoost h22: устойчивость рекомендованной `T2S4.Kc`, dev 2017–2021", "",
           f"Статус: исследовательский результат (потолок). Карточка `S6_CARD.md`, регистрация до счёта; строки реестра `T2S6.*`: reg {reg_n}, res {res_n}. Решение (42) на dev (строгое окно t⁺ ≤ 31.12.2021, `stat.boot.ni_upper`, "
           f"B = 2000, seed 2811, зёрна усредняются по (61)) — против базы `{C.base_label}` + {C.base_kl} (она же действующая рекомендованная; одно зерно 42). Снимок входов `{inputs_sha()}`. "
           "Запас до цели допустимой потерей не считается (Ж-317); критерии, таргеты, выборка не менялись (Ж-323 п. 8). `n_jobs = 2`; вложение базы проверено побитно (`run control`). "
           f"Запись расчёта (id, sha кода из реестра, время): {code_line()}.", ""]
    out += tab(["версия", "что", "КЛ (выбор на своём ряде)", "М17 dev", "потеря против базы, %", "верхняя 90 %, %", "лет не хуже базы из 5", "бумаг не хуже базы из 17", "та же версия, КЛ0: потеря % / верхняя %", "вердикт (42)"], dev_rows(base)) + [""]
    t = us_table()
    if t is not None:
        ids = list(t.index)
        cx = {k: chain.complexity(C, k) if k != "REC" else lad.complexity(C, "REC") for k in ids}
        out += ["Показатели устойчивости (карточка, разд. 3; правило (42) не меняют): десять независимых наборов зёрен на версию, dev.", ""]
        out += stability_block(ids, {k: float(t.loc[k, "m17_dev"]) for k in ids}, cx) + [""]
    out += ["Лестницы шли до первого не прошедшего (50); сочетания — по порядку карточки; шага S1 нет (база — одно зерно). Версии, не принятые на dev, на full не считались.", ""]
    return out


def version(k: str) -> dict:
    """Строка версии на full: база («REC») или принятый кандидат."""
    if k == "REC":
        raw, fin, pick = lad.base_raw(C, "full"), lad.base_fin(C, "full"), C.base_kl
    else:
        raw, fin, pick = chain.raw_of(C, k, "full"), chain.fin_of(C, k, "full"), chain.dec(C)[k]["pick"]
    L = evalu.pair_L(raw, fin)
    Q = ucalc.q_by_ticker(L, "a", YEARS)
    yr, _ = m17.m17_by_year(L, ["a", "b"], list(YEARS))
    return {"pick": pick, "full": sel.m17_pair(raw, fin, C.h, "full")["M17"], "dev": sel.m17_pair(raw, fin, C.h, "dev")["M17"], "years": {int(y): float(yr.loc[y, "a"]) for y in yr.index},
            "all": ucalc.mean_without(Q, None), "nohydr": ucalc.mean_without(Q, "HYDR"), "cx": chain.complexity(C, k) if k != "REC" else lad.complexity(C, "REC")}


def full_text() -> list:
    dec = {r["id"]: r["decision"] for r in chain.status(C) if "decision" in r}
    ids = ["REC"] + [k for k in dec if dec[k]["accepted"]]
    V = {k: version(k) for k in ids}
    cx, g, lab = {k: v["cx"] for k, v in V.items()}, C.goal, lambda k: S.C.base_label + " (действующая рекомендованная)" if k == "REC" else C.rid(k)  # noqa: E731
    out = ["# S6_FULL — XGBoost h22: устойчивость рекомендованной `T2S4.Kc`, full 2017–2025", "",
           f"Статус: исследовательский результат (потолок). М17 full — только действующей рекомендованной и принятых по (42) на dev (70); КЛ каждой версии выбрана на её собственном ряде по dev. Цель {g:.3f}. Снимок входов `{inputs_sha()}`. "
           "Не принятые на full не считались и не показаны. Запись расчёта: " + code_line() + ".", ""]
    out += tab(["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in YEARS],
               [[lab(k), V[k]["pick"], f(V[k]["full"]), f"{g:.3f}", f"{100 * (g - V[k]['full']) / g:+.1f}", "да" if V[k]["full"] <= g else "нет", f(V[k]["dev"])] + [f(V[k]["years"][y], 3) for y in YEARS] for k in ids]) + [""]
    out += ["Сложность (43), (88): параметры = число листьев всех деревьев модели (среднее по моделям якорей и зёрен); время — медиана по моделям ряда и прогноз SBER за год, `n_jobs = 2` у новых рядов, при параллельной нагрузке (порядок величин):", ""]
    out += tab(["версия", "входы", "деревья ср. (мин–макс)", "листьев на модель (мин–макс)", "моделей за 2017–2025", "зёрна", "время обучения модели, с", "время прогноза SBER за год, с", "М17 dev"],
               [[lab(k), cx[k]["features"], f"{cx[k]['trees_mean']:.1f} ({cx[k]['trees_min']}–{cx[k]['trees_max']})", f"{cx[k]['leaves_model']:.0f} ({cx[k]['leaves_min']}–{cx[k]['leaves_max']})", cx[k]["n_models"], cx[k]["seeds"],
                 f"{cx[k]['fit_sec']:.3f}", "—" if cx[k]["pred_sec"] is None else f"{cx[k]['pred_sec']:.4f}", f(V[k]["dev"])] for k in ids]) + [""]
    out += ["М17 full и М17 full без HYDR (диагностика (45), просмотр (71)):", ""]
    out += tab(["версия", "М17 full (17 бумаг)", "М17 full без HYDR", "цель достигнута (17)", "без HYDR"], [[lab(k), f(V[k]["all"]), f(V[k]["nohydr"]), "да" if V[k]["all"] <= g else "нет", "да" if V[k]["nohydr"] <= g else "нет"] for k in ids]) + [""]
    t = us_table()
    if t is None:
        return out + ["Показатели устойчивости (`USTOJ.csv`) ещё не считались, рекомендованная не выбрана."]
    out += ["Показатели устойчивости и граница Парето (М17 dev, листья) — dev (карточка, разд. 3):", ""] + stability_block(ids, {k: float(t.loc[k, "m17_dev"]) for k in ids}, cx) + [""]
    rec = chain.recommended(C, cx, {k: {"u1": float(t.loc[k, "u1"]), "u2": float(t.loc[k, "u2"])} for k in ids})
    r = V[rec]
    out += [f"**Рекомендованная по (43) среди действующей и принятых: `{lab(rec) if rec != 'REC' else C.base_label}`: М17 full {r['full']:.4f} при цели {g:.3f}** — " + (f"цель превзойдена на {100 * (g - r['full']) / g:.1f} % (запас допустимой потерей не считался). " if r["full"] <= g else "цель не достигнута. ") +
            ("Принятая ступень проще или при равной сложности устойчивее действующей." if rec != "REC" else "Принятых ступеней, проще или при равной сложности устойчивее действующей, нет: она остаётся."), ""]
    if rec != "REC":
        a, b = cx[rec]["leaves_model"] * cx[rec]["seeds"], cx["REC"]["leaves_model"] * cx["REC"]["seeds"]
        out += [f"Выигрыш по сложности (43) у `{lab(rec)}` против действующей: листьев {a:.0f} против {b:.0f} ({100 * (a - b) / b:+.1f} %); цена — М17 dev {V[rec]['dev']:.4f} против {V['REC']['dev']:.4f} ({100 * (V[rec]['dev'] / V['REC']['dev'] - 1):+.2f} %), "
                f"full {V[rec]['full']:.4f} против {V['REC']['full']:.4f} ({100 * (V[rec]['full'] / V['REC']['full'] - 1):+.2f} %); u1 {t.loc[rec, 'u1']:.3f} против {t.loc['REC', 'u1']:.3f}. Разница — показатель для решения владельца; точная версия `T2S4.Kc` остаётся отдельно (Ж-322).", ""]
    more = [k for k in ids if k != "REC" and float(t.loc[k, "u1"]) < float(t.loc["REC", "u1"]) and k != rec]
    out += ["Устойчивее по u1, но сложнее (не вытесняют по (43)): " + ("; ".join(f"`{C.rid(k)}` (u1 {t.loc[k, 'u1']:.3f} против {t.loc['REC', 'u1']:.3f}; листьев {cx[k]['leaves_model'] * cx[k]['seeds']:.0f} против {cx['REC']['leaves_model'] * cx['REC']['seeds']:.0f}; М17 dev {V[k]['dev']:.4f} против {V['REC']['dev']:.4f}; full {V[k]['full']:.4f} против {V['REC']['full']:.4f})" for k in more) or "таких нет") + ".", "",
            "Не принятые ступени: " + ("; ".join(f"`{C.rid(k)}` ({what(k, d)}): потеря {d['ni']['loss_pct']:+.3f} %, верхняя {d['ni']['upper90_pct']:+.3f} %, " + (cal_verdict(d) if d["cfg"].get("cal") == "KL3r" else verdict(d)) for k, d in dec.items() if not d["accepted"]) or "таких нет") + ".", ""]
    return out


def build(scope: str) -> list:
    return {"dev": dev_text, "full": full_text, "dx": dxrep.text}[scope]()


def main(a: list) -> int:
    return rep.main(a, PATH, build, "python3 -m models_v2.gl3v.t2s6.report --write|--check dev|full|dx")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
