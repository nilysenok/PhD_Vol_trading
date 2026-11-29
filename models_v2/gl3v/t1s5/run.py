"""T1S5: запуск (карточка `RAZBOR_9/LIST_HJ1.md`). python3 -W ignore -m models_v2.gl3v.t1s5.run --dev | --full
--dev: регистрация пар K1, E1, R3 (независимые измерения) ДО счёта; счёт; решение (42) против точной (FINAL + КЛ1); сочетание принятых (регистрация Kc перед его счётом);
--full: full принятых (регистрация до расчёта). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from . import calc as C, spec as S, tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--dev", "--full")
DEC, INP = S.DOCS / "decision.json", S.DOCS / "inputs.json"
S4D = S.S4.DOCS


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
    """Один кандидат: пары уже зарегистрированы; ряд; КЛ по (24) на своём ряде (37) — у K1 калибровки нет; решение (42). Возвращает (строка, строки КЛ, годы, бумаги)."""
    name, sp = S.name_of(comps), S.build(comps)
    ids = S.ids_of(name, sp)
    need_registered(ids, "dev")
    base = C.series_of(sp, S.H, "dev")
    pick, rows, sel = ("KL0", [], base) if sp.sig else C.select(base, S.H, sp.kls)
    step = TB.step_row(name, comps, sp, pick, sel)
    save(base, name, "KL0", "dev")
    if pick != "KL0":
        save(sel, name, pick, "dev")
    res = {ids[0]: rows[0]["M17_KL0"] if rows else step["m17_simple"]} | {f"{S.PFX}{name}.{r['variant']}": r["M17"] for r in rows}
    vrows = [{"cand": name} | {k: v for k, v in r.items() if k != "window"} for r in rows]
    if name == "K1":  # справочно: что дал бы выбор КЛ по (24) поверх K1 (без решения)
        dpick, drows, dsel = C.select(base, S.H, S.COMMON)
        step["diag_kl"], step["diag_m17"] = dpick, float(drows[0]["M17_KL0"] if dpick == "KL0" else next(r["M17"] for r in drows if r["selected"]))
        save(dsel, name, "KLsel", "dev")
        res[ids[1]] = step["diag_m17"]
        vrows += [{"cand": "K1-diag"} | {k: v for k, v in r.items() if k != "window"} for r in drows]
    record(res)
    yrs, tks = TB.years_ticks(sel)
    return step, vrows, [a | {"cand": name} for a in yrs], [a | {"cand": name} for a in tks]


def combos(passed: list, single: dict) -> list:
    """Сочетание принятых; не принято — убирается версия с наибольшей одиночной потерей, и так до двух (одна — уже проверена)."""
    comps, out = list(passed), []
    while len(comps) >= 2:
        key = tuple(c for c in S.SINGLES if c in comps)
        register(S.ids_of(S.name_of(key), S.build(key)), "dev", "select")
        res = run_candidate(key)
        out.append(res)
        if res[0]["passed"]:
            break
        comps.remove(max(comps, key=lambda c: single[c]["loss_pct"]))
    return out


def recommend(steps: list) -> dict:
    """Простейшая из прошедших (43): параметры, затем компоненты, затем переоценки, затем М17 dev; R1 — всегда кандидат (прошла в S4)."""
    ok = [s for s in steps if s["passed"]]
    best = min(ok, key=lambda s: (s["params"], s["components"], s["refits"], s["m17_simple"]))
    return best | {"exhausted": best["cand"] == "R1"}


def r1_row() -> dict:
    sp = S.BASE
    return TB.step_row("R1", (), sp, "KL1", r1_frames_one()) | {"comps": "R1", "id": "T1S4.h1.R1"}


def r1_frames_one() -> pd.DataFrame:
    return TB.r1_frames("KL1")[0]


def run_dev() -> int:
    C.panel("dev")
    for c in S.SINGLES:  # независимые измерения: пары регистрируются до первого счёта
        register(S.ids_of(c, S.build((c,))), "dev", "select")
    steps, single, vrows, years, ticks = [r1_row()], {}, [], [], []
    for c in S.SINGLES:
        st, v, y, t = run_candidate((c,))
        steps.append(st)
        single[c] = st
        vrows, years, ticks = vrows + v, years + y, ticks + t
        print(f"{c}: {st['loss_pct']:.2f}/{st['upper90_pct']:.2f} {'да' if st['passed'] else 'нет'}; против R1 {st['r1_loss_pct']:.2f}/{st['r1_upper90_pct']:.2f}")
    for st, v, y, t in combos([c for c in S.SINGLES if single[c]["passed"]], single):
        steps.append(st)
        vrows, years, ticks = vrows + v, years + y, ticks + t
        print(f"{st['cand']}: {st['loss_pct']:.2f}/{st['upper90_pct']:.2f} {'да' if st['passed'] else 'нет'}")
    k1 = single["K1"]
    pos = [TB.position_row("R1 + КЛ0", TB.r1_frames("KL0")), TB.position_row("K1", [pd.read_parquet(S.series_path("K1", "KL0", "dev"))]), TB.position_row("R1 + КЛ1", TB.r1_frames("KL1"))]
    dec = {"h1": {"steps": steps, "controls": [TB.control_row(s) for s in ("T1S.S1", "T1S2.R1")], "positions": pos, "recommended": recommend(steps), "k1_diag": [k1["diag_kl"], k1["diag_m17"]]}}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "s5_dev_variants.csv").write_text(render.csv_text(pd.DataFrame(vrows)), encoding="utf-8")
    (S.DOCS / "s5_dev_years.csv").write_text(render.csv_text(pd.DataFrame(years)), encoding="utf-8")
    (S.DOCS / "s5_dev_ticks.csv").write_text(render.csv_text(pd.DataFrame(ticks)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    INP.write_text(json.dumps(inputs(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("рекомендована:", dec["h1"]["recommended"]["cand"])
    return 0


def inputs() -> dict:
    """Снимок закрытых чисел: точная, R1 (dev и full из S4), решение S4 по R1 (класс № 178: отчёты читают только эти файлы)."""
    s4 = json.loads((S4D / "decision.json").read_text(encoding="utf-8"))["h1"]["steps"]
    fr = pd.read_csv(S4D / "s4_full_rows.csv")
    return {"exact_h1": TB.T4.exact_numbers(S.H) | {"goal": S.GOAL}, "r1_full": fr[fr["cand"] == "R1"].iloc[0].to_dict(),
            "r1_s4": next(s for s in s4 if s["cand"] == "R1"), "card_sha": S.card_sha()}


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))["h1"]
    rows, years, ticks = [], [], []
    for s in (x for x in dec["steps"] if x["passed"] and x["cand"] != "R1"):
        name, comps, kl = s["cand"], S.comps_of(s["cand"]), s["selected_kl"]
        fid = [f"{S.PFX}F{name}"]
        register(fid, "full", "full")
        need_registered(fid, "full")
        base = C.series_of(S.build(comps), S.H, "full")
        sel = base if S.build(comps).sig else C.calibrate(base, S.H, kl)
        save(sel, name, kl, "full")
        r, y, t = TB.full_row(name, kl, sel)
        record({fid[0]: r["m17_full"]})
        rows.append(r | {"kl": kl})
        years += [a | {"cand": name} for a in y]
        ticks += [a | {"cand": name} for a in t]
        print(f"full {name} {kl}: М17 {r['m17_full']:.4f} (цель {r['goal']})")
    for n, x in (("s5_full_rows.csv", rows), ("s5_full_years.csv", years), ("s5_full_ticks.csv", ticks)):
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return {"--dev": run_dev, "--full": run_full}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
