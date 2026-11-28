"""T1S3: запуск абляции HAR-J h = 1. python3 -W ignore -m models_v2.gl3v.t1s3.s3_run --dev | --full | --time
--dev: единичные абляции от FINAL, ссылочные Cj и Dd, контроль Ak (без регистрации), затем сочетание принятых (регистрация кандидата ДО его расчёта);
--full: full принятых новых кандидатов; --time: время обучения (вычисление, не выбор). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import time
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s2 import s2_tables as T2
from . import s3_calc as C, s3_spec as S, s3_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--dev", "--full", "--time")
DEC, TIM, INP = S.DOCS / "decision.json", S.DOCS / "timing.json", S.DOCS / "inputs.json"
MAX_Z = 3  # попыток сочетания (карточка, разд. 3)
PRIOR = {"T1S.S1": ("T1/S/decision.json", 1), "T1S2.R1": ("T1/S2/decision.json", 2)}  # прежние принятые: id, (файл решения, шаг переобучения)


def register(ids: list, scope: str, role: str) -> None:
    for i in ids:
        try:
            reestr.register(i, "T1", S.CYCLE, scope, S.code_sha(), S.card_sha(), note=f"role={role};card={S.card_sha()[:8]}", h=S.H)
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise


def need_registered(ids: list, scope: str) -> None:
    have = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(S.H) and r["scope"] == scope}
    for i in ids:
        r = have.get(i)
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{i}: не зарегистрирована или код/карточка изменены после регистрации")


def record(res: dict) -> None:
    done = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    for i, x in res.items():
        if i not in done:
            reestr.record(i, float(x), h=S.H)


def save(df: pd.DataFrame, name: str, kl: str, window: str) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(S.series_path(name, kl, window), index=False)


def run_candidate(comps: tuple) -> tuple:
    """Один кандидат: регистрация до расчёта, ряд, КЛ по (24) на своём ряде, решение (42). Возвращает (строка решения, строки выбора КЛ)."""
    name, sp = S.name_of(comps), S.build(comps)
    ids = S.ids_of(name, sp)
    register(ids, "dev", "select")
    need_registered(ids, "dev")
    t0 = time.perf_counter()
    base = C.series_of(sp, S.H, "dev")
    secs = round(time.perf_counter() - t0, 3)
    pick, rows, sel = C.select(base, S.H, sp.kls)
    step = TB.step_row(name, comps, sp, pick, sel, secs)
    if name == "Cj":
        step["s1_vs_cand"] = TB.s1_vs_candidate(sel)
    save(base, name, "KL0", "dev")
    if pick != "KL0":
        save(sel, name, pick, "dev")
    record({ids[0]: rows[0]["M17_KL0"]} | {f"{S.PFX}{name}.{r['variant']}": r["M17"] for r in rows})
    return step, [{"cand": name} | {k: v for k, v in r.items() if k != "window"} for r in rows]


def combos(passed: list, steps: dict, run) -> list:
    """Сочетание всех принятых единичных абляций; не принято — убирается абляция с наибольшей собственной потерей; не более MAX_Z попыток (карточка, разд. 3)."""
    comps, out = list(passed), []
    while len(comps) >= 2 and len(out) < MAX_Z:
        res = run(tuple(comps))
        out.append(res)
        if res[0]["passed"]:
            break
        comps.remove(max(comps, key=lambda c: steps[c]["loss_pct"]))
    return out


def recommend(steps: list, prior: list) -> dict:
    """Рекомендованная: среди принятых новых и прежних (S1, R1) — меньше параметров, затем реже переобучение, затем ниже М17 dev."""
    ok = [s for s in steps if s["passed"]] + prior
    best = min(ok, key=lambda s: (s["params"], -s["refit_k"], s["m17_simple"]))
    return best | {"prior": best in prior}


def prior_rows() -> list:
    """Прежние принятые версии из закрытых решений (S1: T1/S, R1: T1/S2): число параметров, шаг, М17 dev, потеря и граница."""
    out = []
    for sid, (rel, k) in PRIOR.items():
        steps = json.loads((S.ROOT / "docs/otchety/gl3v" / rel).read_text(encoding="utf-8"))["h1"]["steps"]
        s = next(x for x in steps if x["cand"] == sid.split(".")[-1] and x["passed"])
        out.append({"cand": sid, "params": s["params"], "refit_k": k, "m17_simple": s["m17_simple"], "loss_pct": s["loss_pct"], "upper90_pct": s["upper90_pct"],
                    "selected_kl": s["selected_kl"], "passed": True})
    return out


def run_dev() -> int:
    C.panel("dev")
    steps, vrows, single = [], [], {}
    for name in S.SINGLES + S.REFS:
        step, rows = run_candidate((name,))
        steps.append(step)
        vrows += rows
        single[name] = step
        print(f"{name}: КЛ {step['selected_kl']}, потеря {step['loss_pct']:.2f} %, граница {step['upper90_pct']:.2f} %, принят {step['passed']}")
    control = TB.control_row()
    for step, rows in combos([n for n in S.SINGLES if single[n]["passed"]], single, run_candidate):
        steps.append(step)
        vrows += rows
    prior = prior_rows()
    dec = {"h1": {"steps": steps, "control": control, "prior": prior, "recommended": recommend(steps, prior)}}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "s3_dev_variants.csv").write_text(render.csv_text(pd.DataFrame(vrows)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    INP.write_text(json.dumps(inputs(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("рекомендована", dec["h1"]["recommended"]["cand"])
    return 0


def inputs() -> dict:
    """Снимок закрытых чисел для отчётов (класс № 178): эталоны FIX, прежние решения S, S2, строка NI_FIX контроля K6x0."""
    ni = pd.read_csv(S.ROOT / "docs/otchety/gl3v/STAT/NI_FIX.csv")
    k6 = ni[(ni["h"] == S.H) & (ni["simple_id"] == S.K6_ID) & (ni["exact_id"] == "T1-FULL-FINAL")].iloc[0]
    out = {"ni_k6x0": {k: float(k6[k]) for k in ("loss_pct", "upper90_pct")}}
    for key, sid in (("exact", S.EXACT[0]), ("s1", S.S1_ID), ("k6", S.K6_ID)):
        v = T2.SS.find_version(S.H, sid, S.EXACT[1])
        out[key] = {"series_id": sid, "m17_dev": v["numbers"]["m17_dev"], "m17_full": v["numbers"]["m17_full"]}
    for rel, key in (("T1/S/decision.json", "closed_s"), ("T1/S2/decision.json", "closed_s2")):
        steps = json.loads((S.ROOT / "docs/otchety/gl3v" / rel).read_text(encoding="utf-8"))["h1"]["steps"]
        out[key] = [{k: s.get(k) for k in ("cand", "params", "loss_pct", "upper90_pct", "passed")} for s in steps if "loss_pct" in s]
    return out


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))["h1"]
    rows, years, ticks = [], [], []
    for s in (x for x in dec["steps"] if x["passed"]):
        name, comps, kl = s["cand"], tuple(s["comps"].split("+")), s["selected_kl"]
        fid = [f"{S.PFX}F{name}"]
        register(fid, "full", "full")
        need_registered(fid, "full")
        sel = C.calibrate(C.series_of(S.build(comps), S.H, "full"), S.H, kl)
        r, y, t = TB.full_row(name, kl, sel)
        save(sel, name, kl, "full")
        record({fid[0]: r["m17_full"]})
        rows.append(r | {"comps": s["comps"], "kl": kl})
        years += [a | {"cand": name} for a in y]
        ticks += [a | {"cand": name} for a in t]
        print(f"full {name} {kl}: М17 {r['m17_full']:.4f} (цель {S.GOAL})")
    for n, x in (("s3_full_rows.csv", rows), ("s3_full_years.csv", years), ("s3_full_ticks.csv", ticks)):
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    return 0


def run_time() -> int:
    if not DEC.exists():
        print("время не мерится: нет decision.json")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))["h1"]
    p, out = C.panel("dev"), {}
    out["exact"] = T2.time_exact(p, S.H)
    for s in dec["steps"]:
        if s["passed"] or s["cand"] == "Cj":
            sp = S.build(tuple(s["comps"].split("+")))
            X, ok = C.x_of(p, sp.regs)
            out[s["cand"]] = T2.time_version(p, X, ok, sp.het, S.H)
    X, ok = C.x_of(p, ("d", "w", "m"))
    out["Ak"] = T2.time_version(p, X, ok, "fe", S.H)
    TIM.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return {"--dev": run_dev, "--full": run_full, "--time": run_time}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
