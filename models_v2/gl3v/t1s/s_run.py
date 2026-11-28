"""T1S: запуск лестницы упрощения HAR-J h = 1, 5. python3 -W ignore -m models_v2.gl3v.t1s.s_run --dev | --full
--dev — по каждому h лестница S1…S4: регистрация ступени ДО её расчёта, расчёт, выбор КЛ по (24), решение (42), остановка на первой не прошедшей;
--full — full простейшей прошедшей ступени (если это не S0), регистрация до расчёта. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import time
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from . import s_calc as C, s_spec as S, s_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--dev", "--full")
DEC, TIM = S.DOCS / "decision.json", S.DOCS / "timing.json"


def ids_of(cand: str) -> list:
    """Пары ступени: ряд без КЛ и по варианту КЛ; у S2 нового ряда нет — одна пара решения."""
    return [f"{S.PFX}S2.sel"] if cand == "S2" else [f"{S.PFX}{cand}.{v}" for v in ("KL0",) + S.VARS[cand]]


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


def save(df: pd.DataFrame, cand: str, kl: str, window: str, h: int) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(S.series_path(cand, kl, window, h), index=False)


def run_h(h: int, tim: dict) -> tuple:
    """Лестница одного горизонта: (решение, строки вариантов)."""
    prev, s1, kl1, steps, vrows, passed = TB.s0_frames(h, "dev"), None, None, [], [], "S0"
    C.panel("dev")  # загрузка панели вне замера времени
    for cand in S.LADDER:
        if cand == "S2" and kl1 != "KL4":
            steps.append({"cand": "S2", "h": h, "status": "совпадает с S1 (потикерная КЛ4 не выбрана)"})
            continue
        ids = ids_of(cand)
        register(ids, h, "dev", "select")
        need_registered(ids, h, "dev")
        t0 = time.perf_counter()
        base = s1 if cand == "S2" else C.series_of(cand, h, "dev")
        tim[f"{cand}.h{h}"] = round(time.perf_counter() - t0, 3)
        alts = {v: C.calibrate(base, h, v) for v in S.VARS[cand]}
        rows, pick = C.dev_rows(base, alts, h)
        sel = base if pick == "KL0" else alts[pick]
        step = TB.ladder_step(cand, h, pick, sel, prev, 0.0 if cand == "S2" else tim[f"{cand}.h{h}"])
        if cand != "S2":
            save(base, cand, "KL0", "dev", h)
        if pick != "KL0":
            save(sel, cand, pick, "dev", h)
        vrows += [{"cand": cand, "h": h} | {k: v for k, v in r.items() if k != "window"} for r in rows]
        if cand == "S2":
            record({ids[0]: step["m17_simple"]}, h)
        else:
            record({f"{S.PFX}{cand}.KL0": rows[0]["M17_KL0"]} | {f"{S.PFX}{cand}.{r['variant']}": r["M17"] for r in rows}, h)
        steps.append(step)
        if cand == "S1":
            s1, kl1 = base, pick
        if not step["passed"]:
            break
        prev, passed = [sel], cand
    return {"h": h, "steps": steps, "simplest": passed, "stopped_at": next((s["cand"] for s in steps if s.get("passed") is False), None)}, vrows


def run_dev() -> int:
    dec, vrows, tim = {}, [], {}
    for h in S.HS:
        d, v = run_h(h, tim)
        dec[f"h{h}"] = d
        vrows += v
        print(f"h={h}: простейшая прошедшая {d['simplest']}; остановка на {d['stopped_at']}")
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "s_dev_variants.csv").write_text(render.csv_text(pd.DataFrame(vrows)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    TIM.write_text(json.dumps(tim, indent=1, sort_keys=True), encoding="utf-8")
    return 0


def run_full() -> int:
    dec = json.loads(DEC.read_text()) if DEC.exists() else {}
    rows, years, ticks = [], [], []
    for h in S.HS:
        d = dec.get(f"h{h}")
        if not d or d["simplest"] == "S0":
            print(f"h={h}: full не считается: простейшая версия — текущая S0 (ряд full уже есть) или dev не считался")
            continue
        cand = d["simplest"]
        kl = next(s["selected_kl"] for s in d["steps"] if s["cand"] == cand)
        fid = [f"{S.PFX}F{cand}"]
        register(fid, h, "full", "full")
        need_registered(fid, h, "full")
        sel = C.calibrate(C.series_of(cand, h, "full"), h, kl)
        r, y, t = TB.full_row(cand, h, kl, sel)
        save(sel, cand, kl, "full", h)
        record({fid[0]: r["m17_full"]}, h)
        rows.append(r)
        years += y
        ticks += t
        print(f"h={h}: full {cand} {kl}: М17 {r['m17_full']:.4f} (цель {r['goal']})")
    for name, x in (("s_full_rows.csv", rows), ("s_full_years.csv", years), ("s_full_ticks.csv", ticks)):
        if x:
            (S.DOCS / name).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return run_dev() if argv[0] == "--dev" else run_full()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
