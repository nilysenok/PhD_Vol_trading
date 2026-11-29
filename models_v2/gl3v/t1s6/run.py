"""T1S6: запуск Cjg (HAR-J h5, свободный член по долгому уровню бумаги). python3 -W ignore -m models_v2.gl3v.t1s6.run --dev | --full
--dev: регистрация 7 пар ДО расчёта, ряд Cjg, КЛ по (24) на своём ряде (37), решение (42) против точной, контроль CjgP;
--full: только принятая (decision.json); регистрация `T1S6.h5.Cjg.full.<КЛ>` до счёта. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s4 import s4_tables as T4
from . import calc as C, spec as S, tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--dev", "--full")
DEC, INP = S.DOCS / "decision.json", S.DOCS / "inputs.json"


def register(ids: list, scope: str, role: str, psha: str) -> None:
    for i in ids:
        try:
            reestr.register(i, "T1", S.CYCLE, scope, S.code_sha(), psha, note=f"role={role};card={S.card_sha()[:8]};spec={S.spec_sha()[:8]}", h=S.H)
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise


def need_registered(ids: list, scope: str, psha: str) -> None:
    have = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(S.H) and r["scope"] == scope}
    for i in ids:
        r = have.get(i)
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != psha:
            raise SystemExit(f"{i} (h={S.H}): не зарегистрирована или код/карточка/данные изменены после регистрации")


def record(res: dict) -> None:
    done = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    for i, x in res.items():
        if i not in done:
            reestr.record(i, float(x), h=S.H)


def save(df: pd.DataFrame, kl: str, window: str) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(S.series_path(kl, window), index=False)


def pick_series(base: pd.DataFrame) -> tuple:
    """КЛ по правилу (24) на СОБСТВЕННОМ ряде кандидата (37)."""
    return C.select(base, S.H, S.KLS)


def inputs() -> dict:
    """Снимок закрытых чисел для отчётов (класс № 178): точная, Cjfe и отвергнутые P1 (S4) и P1 (S2) того же измерения."""
    from models_v2.gl3v.t1s4 import s4_spec as S4
    s4 = json.loads((S4.DOCS / "decision.json").read_text(encoding="utf-8"))["h5"]["steps"]
    s2 = json.loads((S4.S2.DOCS / "decision.json").read_text(encoding="utf-8"))["h5"]["steps"]
    keep = ("cand", "loss_pct", "upper90_pct", "params", "m17_simple", "passed")
    return {"exact_h5": T4.exact_numbers(S.H) | {"goal": S.GOAL}, "cjfe": {k: x for k, x in next(s for s in s4 if s["cand"] == "Cjfe").items() if k in keep},
            "s4_p1": {k: x for k, x in next(s for s in s4 if s["cand"] == "P1").items() if k in keep},
            "s2_p1": {k: x for k, x in next(s for s in s2 if s["cand"] == "P1").items() if k in keep},
            "cjfe_full": pd.read_csv(S4.DOCS / "s4_full_rows.csv").query("cand == 'Cjfe' and h == 5").iloc[0].to_dict()}


def run_dev() -> int:
    p = C.panel("dev")
    psha = S.params_sha(p)
    ids = S.ids_of() + [S.CTRL_ID]
    register(ids, "dev", "select", psha)
    need_registered(ids, "dev", psha)
    lvl = C.level_m(p)
    base = C.series_of("m", S.H, "dev", lvl)
    pick, rows, sel = pick_series(base)
    step = TB.step_row(pick, sel)
    save(base, "KL0", "dev")
    for r in rows:
        save(C.calibrate(base, S.H, r["variant"]), r["variant"], "dev")
    prow, psum = TB.perm_control(p, lvl, step["m17_simple"])
    record({ids[0]: rows[0]["M17_KL0"]} | {f"{S.PFX}{S.NAME}.{r['variant']}": r["M17"] for r in rows} | {S.CTRL_ID: psum["m17_mean"]})
    yrs, tks = TB.by_year_ticker(sel)
    dec = {"h5": {"step": step, "accepted": bool(step["passed"]), "perm": psum, "perm_rows": prow, "kappa": TB.kappa_by_step(p, lvl), "years": yrs, "ticks": tks,
                  "variants": [{k: v for k, v in r.items() if k != "window"} for r in rows]}}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "s6_dev_variants.csv").write_text(render.csv_text(pd.DataFrame(dec["h5"]["variants"])), encoding="utf-8")
    (S.DOCS / "s6_dev_perm.csv").write_text(render.csv_text(pd.DataFrame(prow)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    INP.write_text(json.dumps(inputs(), indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"h=5: Cjg {step['selected_kl']} M17 {step['m17_simple']:.4f}, потеря {step['loss_pct']:.2f} %, граница {step['upper90_pct']:.2f} % -> "
          f"{'принята' if step['passed'] else 'не принята'}; CjgP p = {psum['p']:.3f}")
    return 0


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 2
    d = json.loads(DEC.read_text(encoding="utf-8"))["h5"]
    if not d["accepted"]:
        print("full не считается: Cjg не принята по (42) на dev")
        return 2
    kl = d["step"]["selected_kl"]
    p = C.panel("full")
    psha = S.params_sha(p)
    register([S.full_id(kl)], "full", "full", psha)
    need_registered([S.full_id(kl)], "full", psha)
    base = C.series_of("m", S.H, "full")
    sel = C.calibrate(base, S.H, kl)
    save(sel, kl, "full")
    r, y, t = TB.full_row(kl, sel)
    record({S.full_id(kl): r["m17_full"]})
    for n, x in (("s6_full_rows.csv", [r | {"kl": kl}]), ("s6_full_years.csv", y), ("s6_full_ticks.csv", t)):
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    print(f"h=5: full Cjg {kl}: М17 {r['m17_full']:.4f} (цель {r['goal']})")
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return {"--dev": run_dev, "--full": run_full}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
