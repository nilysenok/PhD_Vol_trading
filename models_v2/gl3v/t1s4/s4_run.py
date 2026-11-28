"""T1S4: запуск простой HAR-J со скачками, h = 1, 5. python3 -W ignore -m models_v2.gl3v.t1s4.s4_run --dev | --full
--dev: по каждому h база (h1 — Cj из S3, читается; h5 — Cjfe), цепочки размерностей до первого не прошедшего (42), сочетание принятых; регистрация кандидата ДО его расчёта;
--full: full принятых (регистрация до расчёта; Cj h1 — ряд S3). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.stat import series as SS
from models_v2.gl3v.t1s3 import s3_calc as C
from . import s4_spec as S, s4_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--dev", "--full")
DEC, INP = S.DOCS / "decision.json", S.DOCS / "inputs.json"
S3D = S.S3.DOCS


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
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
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
    """Один кандидат: регистрация до расчёта, ряд, КЛ по (24) на своём ряде (37), решение (42). Возвращает (строка решения, строки выбора КЛ)."""
    name, sp = S.name_of(h, comps), S.build(h, comps)
    ids = S.ids_of(name, sp)
    register(ids, h, "dev", "select")
    need_registered(ids, h, "dev")
    base = C.series_of(sp, h, "dev")
    pick, rows, sel = C.select(base, h, sp.kls)
    step = TB.step_row(name, comps, h, sp, pick, sel)
    save(base, name, "KL0", "dev", h)
    if pick != "KL0":
        save(sel, name, pick, "dev", h)
    m = {ids[0]: rows[0]["M17_KL0"]} if rows else {ids[0]: step["m17_simple"]}
    record(m | {f"{S.PFX}{name}.{r['variant']}": r["M17"] for r in rows}, h)
    return step, [{"cand": name, "h": h} | {k: v for k, v in r.items() if k != "window"} for r in rows]


def base_h1() -> tuple:
    """Cj (S3): ряд читается из `T1s3.Cj.*.dev.h1.parquet`, не пересчитывается и не регистрируется заново; выбор КЛ — из решения S3."""
    cj = next(s for s in json.loads((S3D / "decision.json").read_text(encoding="utf-8"))["h1"]["steps"] if s["cand"] == "Cj")
    sel = pd.read_parquet(S.s3_cj_path(cj["selected_kl"], "dev"))
    var = pd.read_csv(S3D / "s3_dev_variants.csv")
    rows = var[var["cand"] == "Cj"].assign(h=1).drop(columns=["window"], errors="ignore").to_dict("records")
    return TB.step_row("Cj", (), 1, S.BASE[1], cj["selected_kl"], sel), rows


def combos(h: int, passed: dict, steps: dict) -> list:
    """Сочетание принятых размерностей; не принято — убирается размерность с наибольшей собственной потерей (карточка, разд. 3)."""
    comps = [passed[d] for d in S.DIMS[h] if d in passed]
    out = []
    while len(comps) >= 2:
        res = run_candidate(tuple(comps), h)
        out.append(res)
        if res[0]["passed"]:
            break
        comps.remove(max(comps, key=lambda c: steps[c]["loss_pct"]))
    return out


def recommend(h: int, steps: list) -> dict:
    """Рекомендованная: среди принятых — меньше параметров, затем реже переобучение, затем ниже М17 dev; принятых нет — точная (FINAL), версия не упрощена."""
    ok = [s for s in steps if s["passed"]]
    if not ok:
        return {"cand": S.FINAL_ID, "comps": "", "exact": True}
    return min(ok, key=lambda s: (s["params"], -s["refit_k"], s["m17_simple"])) | {"exact": False}


def run_h(h: int) -> tuple:
    step, vrows = base_h1() if h == 1 else run_candidate((), h)
    steps, passed, single = [step], {}, {}
    if step["passed"]:
        for dim in S.DIMS[h]:
            for comp in S.CHAIN[dim]:
                st, rows = run_candidate((comp,), h)
                steps.append(st)
                single[comp] = st
                vrows += rows
                if not st["passed"]:
                    break
                passed[dim] = comp
        for st, rows in combos(h, passed, single):
            steps.append(st)
            vrows += rows
    ctrl = [TB.control_row(h, sid) for sid in S.CONTROLS[h]]
    return {"h": h, "steps": steps, "controls": ctrl, "passed_single": passed, "recommended": recommend(h, steps)}, vrows


def inputs() -> dict:
    """Снимок закрытых чисел для отчётов (класс № 178): точная по h, цель, Cj из S3 (full), роли HAR-J в FIX h22."""
    out = {f"exact_h{h}": TB.exact_numbers(h) | {"goal": S.GOALS[h]} for h in S.HS}
    fr = pd.read_csv(S3D / "s3_full_rows.csv")
    out["s3_cj_full"] = fr[fr["cand"] == "Cj"].iloc[0].to_dict()
    out["h22_roles"] = [{"series_id": v["series_id"], "roles": v["r4"]["roles"], "jump": S.has_jump(S.spec_of_series_id(v["series_id"])[0])}
                        for v in SS.fix_versions(22) if v["model"] == "HAR-J" and v["r4"]["roles"]]
    return out


def run_dev() -> int:
    C.panel("dev")
    dec, vrows = {}, []
    for h in S.HS:
        d, v = run_h(h)
        dec[f"h{h}"], vrows = d, vrows + v
        r = d["recommended"]
        print(f"h={h}: " + ", ".join(f"{s['cand']} {s['loss_pct']:.2f}/{s['upper90_pct']:.2f} {'да' if s['passed'] else 'нет'}" for s in d["steps"]) + f"; рекомендована {r['cand']}")
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "s4_dev_variants.csv").write_text(render.csv_text(pd.DataFrame(vrows)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    INP.write_text(json.dumps(inputs(), indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))
    rows, years, ticks = [], [], []
    for h in S.HS:
        for s in (x for x in dec[f"h{h}"]["steps"] if x["passed"]):
            name, comps, kl = s["cand"], tuple(c for c in s["comps"].split("+") if c), s["selected_kl"]
            if h == 1 and name == "Cj":
                sel = pd.read_parquet(S.s3_cj_path(kl, "full"))
            else:
                fid = [f"{S.PFX}F{name}"]
                register(fid, h, "full", "full")
                need_registered(fid, h, "full")
                sel = C.calibrate(C.series_of(S.build(h, comps), h, "full"), h, kl)
                save(sel, name, kl, "full", h)
            r, y, t = TB.full_row(name, h, kl, sel)
            if not (h == 1 and name == "Cj"):
                record({f"{S.PFX}F{name}": r["m17_full"]}, h)
            rows.append(r | {"comps": s["comps"], "kl": kl})
            years += [a | {"cand": name} for a in y]
            ticks += [a | {"cand": name} for a in t]
            print(f"h={h}: full {name} {kl}: М17 {r['m17_full']:.4f} (цель {r['goal']})")
    for n, x in (("s4_full_rows.csv", rows), ("s4_full_years.csv", years), ("s4_full_ticks.csv", ticks)):
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return {"--dev": run_dev, "--full": run_full}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
