"""T1S2: запуск упрощения HAR-J h = 1, 5. python3 -W ignore -m models_v2.gl3v.t1s2.s2_run --dev | --full | --time
--dev: по каждому h цепочки размерностей (P, C, R, F) до первого не прошедшего (42), затем сочетание принятых; регистрация кандидата ДО его расчёта;
--full: full принятых кандидатов (регистрация до расчёта); --time: время обучения и прогноза (вычисление, не выбор). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import time
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from . import s2_calc as C, s2_spec as S, s2_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--dev", "--full", "--time")
DEC, TIM = S.DOCS / "decision.json", S.DOCS / "timing.json"


def register(ids: list, h: int, scope: str, role: str) -> None:
    for i in ids:
        try:
            reestr.register(i, "T1", S.CYCLE, scope, S.code_sha(), S.card_sha(), note=f"role={role};card={S.card_sha()[:8]}", h=h)
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise


def need_registered(ids: list, h: int, scope: str) -> None:
    have = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(h) and r["scope"] == scope}
    for i in ids:
        r = have.get(i)
        if r is None or r["code_sha"] not in (S.code_sha(), *S.LEGACY_CODE_SHA) or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{i} (h={h}): не зарегистрирована или код/карточка изменены после регистрации")


def record(res: dict, h: int) -> None:
    done = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(h)}
    for i, x in res.items():
        if i not in done:
            reestr.record(i, float(x), h=h)


def save(df: pd.DataFrame, name: str, kl: str, window: str, h: int) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(S.series_path(name, kl, window, h), index=False)


def run_candidate(comps: tuple, h: int) -> tuple:
    """Один кандидат: регистрация до расчёта, ряд, КЛ по (24) на своём ряде, решение (42). Возвращает (строка решения, строки выбора КЛ)."""
    name, sp = S.name_of(comps), S.build(h, comps)
    ids = S.ids_of(name, sp)
    register(ids, h, "dev", "select")
    need_registered(ids, h, "dev")
    t0 = time.perf_counter()
    base = C.series_of(sp, h, "dev")
    secs = round(time.perf_counter() - t0, 3)
    pick, rows, sel = C.select(base, h, sp.kls)
    step = TB.step_row(name, comps, h, sp, pick, sel, secs)
    save(base, name, "KL0", "dev", h)
    if pick != "KL0":
        save(sel, name, pick, "dev", h)
    m = {ids[0]: rows[0]["M17_KL0"]} if rows else {ids[0]: step["m17_simple"]}
    record(m | {f"{S.PFX}{name}.{r['variant']}": r["M17"] for r in rows}, h)
    return step, [{"cand": name, "h": h} | {k: v for k, v in r.items() if k != "window"} for r in rows]


def combos(h: int, passed: dict, steps: dict) -> list:
    """Сочетание принятых шагов; не принято — убирается размерность с наибольшей собственной потерей и так далее до одного шага (объявлено в карточке)."""
    comps = [passed[d] for d in S.DIMS[h] if d in passed]
    out = []
    while len(comps) >= 2:
        step, rows = run_candidate(tuple(comps), h)
        out.append((step, rows))
        if step["passed"]:
            break
        comps.remove(max(comps, key=lambda c: steps[c]["loss_pct"]))
    return out


def recommend(h: int, steps: list) -> dict:
    """Рекомендованная: среди принятых — меньше параметров, затем реже переобучение, затем ниже М17 dev; принятых нет — текущая простейшая."""
    ok = [s for s in steps if s["passed"]]
    if not ok:
        return {"cand": S.BASE_ID[h], "comps": "", "current": True}
    return min(ok, key=lambda s: (s["params"], -s["refit_k"], s["m17_simple"])) | {"current": False}


def run_h(h: int, tim: dict) -> tuple:
    C.panel("dev")  # загрузка панели вне замера времени
    steps, vrows, passed, single = [], [], {}, {}
    for dim in S.DIMS[h]:
        for comp in S.CHAIN[dim]:
            step, rows = run_candidate((comp,), h)
            steps.append(step)
            single[comp] = step
            vrows += rows
            tim[f"{comp}.h{h}"] = step["seconds"]
            if not step["passed"]:
                break
            passed[dim] = comp
    for step, rows in combos(h, passed, single):
        steps.append(step)
        vrows += rows
    return {"h": h, "steps": steps, "passed_single": passed, "recommended": recommend(h, steps)}, vrows


def run_dev() -> int:
    dec, vrows, tim = {}, [], {}
    for h in S.HS:
        d, v = run_h(h, tim)
        dec[f"h{h}"], vrows = d, vrows + v
        print(f"h={h}: рекомендована {d['recommended']['cand']} {d['recommended']['comps']}")
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "s2_dev_variants.csv").write_text(render.csv_text(pd.DataFrame(vrows)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (S.DOCS / "inputs.json").write_text(json.dumps(TB.refs(), indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))
    rows, years, ticks = [], [], []
    for h in S.HS:
        for s in (x for x in dec[f"h{h}"]["steps"] if x["passed"]):
            name, comps, kl = s["cand"], tuple(s["comps"].split("+")), s["selected_kl"]
            fid = [f"{S.PFX}F{name}"]
            register(fid, h, "full", "full")
            need_registered(fid, h, "full")
            sel = C.calibrate(C.series_of(S.build(h, comps), h, "full"), h, kl)
            r, y, t = TB.full_row(name, h, kl, sel)
            save(sel, name, kl, "full", h)
            record({fid[0]: r["m17_full"]}, h)
            rows.append(r | {"comps": s["comps"], "kl": kl})
            years += [a | {"cand": name} for a in y]
            ticks += [a | {"cand": name} for a in t]
            print(f"h={h}: full {name} {kl}: М17 {r['m17_full']:.4f} (цель {r['goal']})")
    for n, x in (("s2_full_rows.csv", rows), ("s2_full_years.csv", years), ("s2_full_ticks.csv", ticks)):
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    return 0


def run_time() -> int:
    if not DEC.exists():
        print("время не мерится: нет decision.json")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))
    out = {}
    for h in S.HS:
        p = C.panel("dev")
        out[f"h{h}.exact"] = TB.time_exact(p, h)
        out[f"h{h}.current"] = TB.time_spec(p, S.base_spec(h), h)
        for s in dec[f"h{h}"]["steps"]:
            out[f"h{h}.{s['cand']}"] = TB.time_spec(p, S.build(h, tuple(s["comps"].split("+"))), h)
    TIM.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return {"--dev": run_dev, "--full": run_full, "--time": run_time}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
