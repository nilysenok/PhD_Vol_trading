"""T2S5 / T3S4: общий генератор отчётов упрощения (числа — только из рядов, мет, `decisions*.json`, реестра и манифестов FIX). Текст ничего не вписывает числами руками (№ 125).

N и счётчики — по строкам своего префикса реестра (класс № 178/215). `--check` пересобирает и сравнивает, ничего не пишет.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from models_v2.gl3v.common import m17, reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab, verdict
from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t2s5.case import ADD_YEARS, Case, DEV_YEARS

YEARS = DEV_YEARS + ADD_YEARS
FIX = Path(__file__).resolve().parents[3] / "docs/otchety/gl3v/FIX"


def counts(prefix: str) -> tuple:
    rows = [r for r in reestr.read() if r["id"].startswith(prefix + ".")]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def inputs_sha(cases: list) -> str:
    files = []
    for C in cases:
        files += sorted(p for pat in (f"{C.prefix}.*", f"{C.prefix}_*") for p in C.out.glob(pat) if p.is_file() and p.suffix in (".parquet", ".json"))
        files += list(C.base_dev) + list(C.base_add or ()) + [C.card] + ([C.decisions] if C.decisions.exists() else [])
    return reg.sha_files(files)[:16]


def cfg_text(c: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in c.items() if k not in ("h", "seeds", "hp")) + f", зёрен {len(c['seeds'])}"


def what(C: Case, k: str, d: dict) -> str:
    if k in C.cand:
        return C.cand[k][1]
    if k.startswith("K"):
        return "сочетание вершин (" + ", ".join(f"{x}={v}" for x, v in (d.get("tips") or {}).items()) + ")"
    return "одно зерно 42 на вершине принятых (" + cfg_text(d["cfg"]) + ")"


def ref_numbers(C: Case) -> tuple:
    """(М17 dev, М17 full) действующей рекомендованной из манифеста FIX (None — манифест не хранит числа)."""
    for v in json.loads((FIX / f"FIX_h{C.h}.json").read_text())["versions"]:
        if v["series_id"] == C.rec_label:
            n = v.get("numbers") or {}
            return n.get("m17_dev"), n.get("m17_full")
    return None, None


def fx(x) -> str:
    return "—" if x is None else f(x)


def dev_rows(C: Case, base_m17: float) -> list:
    out = [[C.base_label, "база решений: " + cfg_text(C.base_cfg.__dict__), C.base_kl, f(base_m17), "—", "—", "—", "—", "—", "—", f"спецификация действующей рекомендованной `{C.rec_label}`"]]
    for r in lad.status(C):
        d = r.get("decision")
        if d is None:
            out.append([C.label(r["id"]) if r["id"] in C.cand or r["id"] == "S1" else "K_m", "—", "—", "—", "—", "—", "—", "—", "—", "—", r["status"]])
            continue
        n, st, pv, k0 = d["ni"], d["steady"], d.get("ni_prev"), d.get("kl0")
        vr = d.get("vs_rec")
        out.append([C.rid(r["id"]), what(C, r["id"], d), d["pick"], f(d["dev"]["M17"]), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}", st["years_not_worse"], st["tickers_not_worse"],
                    f"{pv['loss_pct']:+.3f} / {pv['upper90_pct']:+.3f} (против {d['prev']})" if pv else "—",
                    f"{k0['loss_pct']:+.3f} / {k0['upper90_pct']:+.3f}" if k0 else "КЛ0 выбрана", verdict(d) + (f"; против действующей рекомендованной ({'зерно 42' if C.rec_seeds_n == 1 else f'{C.rec_seeds_n} зерна'}): {vr['loss_pct']:+.3f} / {vr['upper90_pct']:+.3f}" if vr else "")])
    return out


def dev_section(C: Case, title: str) -> list:
    base = sel.m17_pair(lad.dev_part(lad.base_raw(C)), lad.dev_part(lad.base_fin(C)), C.h, "dev")["M17"]
    rd, rf = ref_numbers(C)
    out = [f"## {title}", "", f"Цель {C.goal:.3f}. Действующая рекомендованная `{C.rec_label}`: М17 dev {fx(rd)}, full {fx(rf)} (манифест `FIX_h{C.h}.json`). Решение (42) — против базы решений `{C.base_label}` + {C.base_kl} (три зерна, (61)).", ""]
    out += tab(["версия", "что", "КЛ (выбор на своём ряде)", "М17 dev", "потеря против базы, %", "верхняя 90 %, %", "лет не хуже базы из 5", "бумаг не хуже базы из 17",
                "справочно: против последней принятой, потеря % / верхняя %", "та же версия, КЛ0: потеря % / верхняя %", "вердикт (42)"], dev_rows(C, base)) + [""]
    return out


def dev_text(cases: list, title: str, cardname: str, n_note: str) -> list:
    out = [f"# {title} — dev 2017–2021", ""]
    out += [f"Статус: исследовательский результат (потолок). Карточка `{cardname}`, регистрация до счёта; строки реестра: " + "; ".join(f"{p}: reg {counts(p)[0]}, res {counts(p)[1]}" for p in sorted({C.prefix for C in cases})) + ". "
            f"Решение (42) на dev (строгое окно t⁺ ≤ 31.12.2021, `stat.boot.ni_upper`, B = 2000, seed 2811, зёрна усредняются по (61)). Снимок входов `{inputs_sha(cases)}`. "
            f"Запас до цели допустимой потерей не считается (Ж-317). {n_note}", ""]
    for C in cases:
        out += dev_section(C, f"{C.prefix} h{C.h}")
    return out + ["Ступени считались до первого не прошедшего (50); сочетания K_m и S1 — по порядку карточки, S1 последним, поверх вершины принятых.", ""]


def by_year(raw: list, fin: list) -> dict:
    yr, _ = m17.m17_by_year(evalu.pair_L(raw, fin), ["a", "b"], list(YEARS))
    return {int(y): float(yr.loc[y, "a"]) for y in yr.index}


def version(C: Case, k: str, d: dict | None) -> dict:
    from models_v2.gl3v.t2ust import calc as ucalc
    raw, fin, pick = (lad.base_raw(C, "full"), lad.base_fin(C, "full"), C.base_kl) if k == "B" else (lad.raw_of(C, k, "full"), lad.fin_of(C, k, "full"), d["pick"])
    L = evalu.pair_L(raw, fin)
    return {"pick": pick, "full": sel.m17_pair(raw, fin, C.h, "full")["M17"], "dev": sel.m17_pair(raw, fin, C.h, "dev")["M17"], "years": by_year(raw, fin),
            "all": ucalc.mean_without(ucalc.q_by_ticker(L, "a", YEARS), None), "nohydr": ucalc.mean_without(ucalc.q_by_ticker(L, "a", YEARS), "HYDR"), "cx": lad.complexity(C, k)}


def full_section(C: Case, title: str) -> list:
    dec = {r["id"]: r["decision"] for r in lad.status(C) if "decision" in r}
    V = {k: version(C, k, dec.get(k)) for k in ["B"] + [k for k in dec if dec[k]["accepted"]]}
    cx, g, rd, rf = {k: v["cx"] for k, v in V.items()}, C.goal, *ref_numbers(C)
    cx["REC"] = lad.complexity(C, "REC")
    rec = lad.recommended(C, cx)
    lab = lambda k: f"{C.label(k)} (база решений)" if k == "B" else (f"{C.rec_label} (действующая рекомендованная)" if k == "REC" else C.rid(k))  # noqa: E731
    order = ["B", "REC"] + [k for k in V if k != "B"]
    dev_ = lambda k: rd if k == "REC" else V[k]["dev"]  # noqa: E731
    out = [f"## {title}", ""]
    out += tab(["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in YEARS],
               [[lab(k), "см. FIX" if k == "REC" else V[k]["pick"], fx(rf) if k == "REC" else f(V[k]["full"]), f"{g:.3f}", f"{100 * (g - (rf if k == 'REC' else V[k]['full'])) / g:+.1f}",
                 "да" if (rf if k == "REC" else V[k]["full"]) <= g else "нет", fx(dev_(k))] + (["—"] * len(YEARS) if k == "REC" else [f(V[k]["years"][y], 3) for y in YEARS]) for k in order]) + [""]
    out += ["Сложность (43), (88): параметры = число листьев всех деревьев модели (среднее по моделям якорей и зёрен); время — медиана по моделям ряда (обучение) и прогноз SBER за год, `n_jobs = 2` у новых рядов, при параллельной нагрузке (порядок величин; у действующей рекомендованной — из мета её рядов, «—» там, где времени прогноза нет):", ""]
    out += tab(["версия", "входы", "деревья ср. (мин–макс)", "листьев на модель (мин–макс)", "моделей за 2017–2025", "зёрна", "время обучения модели, с", "время прогноза SBER за год, с", "М17 dev"],
               [[lab(k), cx[k]["features"], f"{cx[k]['trees_mean']:.1f} ({cx[k]['trees_min']}–{cx[k]['trees_max']})", f"{cx[k]['leaves_model']:.0f} ({cx[k]['leaves_min']}–{cx[k]['leaves_max']})", cx[k]["n_models"], cx[k]["seeds"],
                 f"{cx[k]['fit_sec']:.3f}", "—" if cx[k]["pred_sec"] is None else f"{cx[k]['pred_sec']:.4f}", fx(dev_(k))] for k in order]) + [""]
    out += ["М17 full и М17 full без HYDR (диагностика (45), просмотр (71); у действующей рекомендованной ряда без HYDR здесь нет):", ""]
    out += tab(["версия", "М17 full (17 бумаг)", "М17 full без HYDR", "цель достигнута (17)", "без HYDR"],
               [[lab(k), fx(rf), "—", "да" if rf is not None and rf <= g else "нет", "—"] if k == "REC" else [lab(k), f(V[k]["all"]), f(V[k]["nohydr"]), "да" if V[k]["all"] <= g else "нет", "да" if V[k]["nohydr"] <= g else "нет"] for k in order]) + [""]
    r = {"dev": rd, "full": rf} if rec == "REC" else V[rec]
    out += [f"Наиболее точная среди базы и принятых по dev (92) — `{lab(min(V, key=lambda k: V[k]['dev']))}`; точная версия FIX `{C.exact_label}` не меняется.", "",
            f"**Рекомендованная по (43) среди принятых и действующей рекомендованной: `{C.rec_label if rec == 'REC' else C.rid(rec)}`: М17 full {r['full']:.4f} при цели {g:.3f}** — " +
            (f"цель превзойдена на {100 * (g - r['full']) / g:.1f} % (запас допустимой потерей не считался). " if r["full"] <= g else "цель не достигнута. ") +
            ("Принятая ступень проще действующей рекомендованной по (43)." if rec != "REC" else "Принятых ступеней, проще действующей рекомендованной, нет: она остаётся."), "",
            "Не принятые ступени: " + ("; ".join(f"`{C.rid(k)}` ({what(C, k, d)}): потеря {d['ni']['loss_pct']:+.3f} %, верхняя {d['ni']['upper90_pct']:+.3f} %, {verdict(d)}" for k, d in dec.items() if not d["accepted"]) or "таких нет") + ". "
            f"Действующая рекомендованная: {cx['REC']['leaves_model']:.0f} листьев на модель × {cx['REC']['seeds']} зёрен, {cx['REC']['features']} входов; выбранная: {cx[rec]['leaves_model']:.0f} × {cx[rec]['seeds']}, {cx[rec]['features']} входов; "
            f"М17 dev {fx(rd)} против {r['dev']:.4f}; на full (просмотр (71)) {fx(rf)} против {r['full']:.4f}.", ""]
    return out


def full_text(cases: list, title: str, n_note: str) -> list:
    out = [f"# {title} — full 2017–2025", "", f"Статус: исследовательский результат (потолок). М17 full — только базы решений и принятых по (42) на dev (70); КЛ каждой версии выбрана на её собственном ряде по dev. Снимок входов `{inputs_sha(cases)}`. "
           f"Не принятые на full не считались и не показаны. {n_note}", ""]
    for C in cases:
        out += full_section(C, f"{C.prefix} h{C.h}")
    return out


def main(a: list, paths: dict, build, usage: str) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in paths:
        text = "\n".join(build(a[1]))
        if a[0] == "--check":
            ok = paths[a[1]].exists() and paths[a[1]].read_text() == text
            print(f"{paths[a[1]].name}: " + ("совпадает с пересборкой" if ok else "РАСХОДИТСЯ с пересборкой"))
            return 0 if ok else 1
        paths[a[1]].write_text(text)
        print(f"записан {paths[a[1]].name}")
        return 0
    print(usage)
    return 2
