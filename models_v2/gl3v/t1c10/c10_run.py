"""T1 цикл 10: запуск. python3 -W ignore -m models_v2.gl3v.t1c10.c10_run --reg | --dev | --full
--reg — регистрация 29 пар dev ДО расчёта (нужна карточка CARD.md); --dev — проверка входа, вложение, счёт dev (h = 22: RS1, Q1, RSQ, контроли, J1a, J1b; h = 5: K1, E1, Z.K1E1 при двух принятых),
таблицы, ряды, decision.json; --full — full принятых на dev (decision.json), регистрация непосредственно перед счётом, КЛ из decision.json; без принятых — отказ ДО регистрации.
Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s import s_calc

from . import c10_eng as E, c10_feat as F, c10_full as FU, c10_h5 as H5, c10_spec as S, c10_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "--dev", "--full")
DEC, INP = S.DOCS / "decision.json", S.DOCS / "inputs.json"
REG_PATH = reestr.REESTR  # тесты подменяют путь (изоляция боевого реестра)


def _note(role: str) -> str:
    return f"role={role};card={S.card_sha()[:8]};seed={S.SEED}"


def _register(i: str, h: int, scope: str, role: str) -> bool:
    try:
        reestr.register(i, "T1", S.CYCLE, scope, S.code_sha(), S.card_sha(), note=_note(role), path=REG_PATH, h=h)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def register_dev() -> int:
    return sum(_register(i, h, "dev", role) for i, h, role in S.dev_items())


def need_registered(pairs: list, scope: str) -> None:
    """pairs — [(id, h)]: все зарегистрированы в этом scope с текущими кодом и карточкой, иначе отказ до расчёта."""
    have = {(r["id"], r["h"]): r for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["scope"] == scope}
    for i, h in pairs:
        r = have.get((i, str(h)))
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{i} (h={h}): не зарегистрирована или код/карточка изменены после регистрации")


def record(res: dict, h: int) -> None:
    done = {(r["id"], r["h"]) for r in reestr.read(REG_PATH) if r["kind"] == "res"}
    for i, x in res.items():
        if (i, str(h)) not in done:
            reestr.record(i, float(x), path=REG_PATH, h=h)


def _jsonable(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def snapshot_reg(scope: str) -> pd.DataFrame:
    """Снимок своих строк реестра цикла (reg) в scope: N закрытого отчёта берётся отсюда, живой реестр отчёт не читает (№ 178/215)."""
    rows = [{"id": r["id"], "h": int(r["h"]), "scope": r["scope"]} for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["id"].startswith(S.PFX) and r["scope"] == scope]
    return pd.DataFrame(rows).sort_values(["h", "id"]).reset_index(drop=True)


def write_tables(T: dict) -> None:
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for name, df in T.items():
        (S.DOCS / name).write_text(render.csv_text(df), encoding="utf-8")


def save_series(ser: dict, window: str) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    for (name, kl, h), df in ser.items():
        df[[c for c in ("date", "ticker", "rv", "tp", "f", "c") if c in df.columns]].to_parquet(S.series_path(name, kl, window, h), index=False)


def run_dev() -> int:
    need_registered([(i, h) for i, h, _ in S.dev_items()], "dev")
    p = s_calc.panel("dev")
    inp = F.check_inputs(F.read_raw("dev"), p)  # первая строка журнала шага; отказ — до любых таблиц
    nest = TB.nest_checks(p, "dev")
    if any(v != 0.0 for v in nest.values()):
        raise SystemExit(f"вложение не побитное: {nest}")
    base = E.b0_frame("dev")
    T, alts = TB.select22(p, base)
    v = T["dev_variants.csv"]
    steps22, krows, years, ticks, ser22, res22 = TB.simplify22(p, base)
    res = {S.PFX + r["variant"]: r["M17"] for _, r in v.iterrows()} | {S.PFX + f"CU-{n}": float(g["M17"].mean()) for n, g in T["dev_draws.csv"].groupby("variant")} | res22
    ser = {(n, "KL0", S.H22): d for n, d in alts.items()} | {(n, kl, S.H22): d for (n, kl), d in ser22.items()}
    steps5, ser5, res5, z_run = [], {}, {}, False
    for name in S.SINGLES5:
        st, kr, y, t, sr, rs = H5.run_one(p, name)
        steps5.append(st)
        krows, years, ticks = krows + kr, years + y, ticks + t
        ser5 |= sr
        res5 |= rs
    if all(s["passed"] for s in steps5):  # сочетание — только при двух принятых; регистрация непосредственно перед счётом
        _register(S.PFX + "Z.K1E1.KL0", S.H5, "dev", "simplify")
        need_registered([(S.PFX + "Z.K1E1.KL0", S.H5)], "dev")
        st, kr, y, t, sr, rs = H5.run_one(p, "Z.K1E1")
        steps5.append(st)
        krows, years, ticks = krows + kr, years + y, ticks + t
        ser5 |= sr
        res5 |= rs
        z_run = True
    ref = H5.reference()
    T |= {"dev_inputs.csv": pd.DataFrame([inp | {f"nest_{k}": x for k, x in nest.items()}]), "dev_simp.csv": pd.DataFrame(steps22 + steps5), "dev_kl.csv": pd.DataFrame(krows),
          "dev_simp_years.csv": pd.DataFrame(years), "dev_simp_tick.csv": pd.DataFrame(ticks), "dev_reg.csv": snapshot_reg("dev")}
    dec = {"select": {"selected": next((r["variant"] for _, r in v.iterrows() if r["selected"]), None), "accepted": [r["variant"] for _, r in v.iterrows() if r["variant"] in S.SELECT and str(r["accepted"]) == "True"],
                      "n_dates_grid": int(p["date"].nunique()), "seed": S.SEED},
           "j1": {"steps": steps22, "recommended": TB.recommend(steps22)}, "h5": {"steps": steps5, "recommended": H5.recommend(steps5, ref["cjfe"]), "z_run": z_run},
           "nest": nest, "code_sha": S.code_sha(), "card_sha": S.card_sha()}
    write_tables(T)
    save_series(ser | {(n, kl, S.H5): d for (n, kl), d in ser5.items()}, "dev")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=_jsonable), encoding="utf-8")
    INP.write_text(json.dumps(ref, indent=1, ensure_ascii=False, default=_jsonable), encoding="utf-8")
    record({k: x for k, x in res.items()}, S.H22)
    record(res5, S.H5)
    print("выбран:", dec["select"]["selected"], "| принятые:", dec["select"]["accepted"], "| J1:", [s["cand"] for s in steps22 if s["passed"]], "| h5:", [s["cand"] for s in steps5 if s["passed"]])
    return 0


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 1
    items = FU.todo(json.loads(DEC.read_text(encoding="utf-8")))
    if not items:
        print("full не считается: ни один вариант не принят на dev")
        return 1
    pairs = [(S.full_id(n), h) for _, n, h, _ in items]
    for (i, h), (_, n, _, _) in zip(pairs, items):
        _register(i, h, "full", "full")
    need_registered(pairs, "full")
    T, ser = FU.compute(items)
    T["full_reg.csv"] = snapshot_reg("full")
    write_tables(T)
    save_series(ser, "full")
    for (i, h), (kind, n, _, kl) in zip(pairs, items):
        rows = T["full_variants.csv"] if kind == "select" else T["full_simp_rows.csv"]
        m = float(rows[rows["variant" if kind == "select" else "cand"] == n].iloc[0]["M17" if kind == "select" else "m17_full"])
        record({i: m}, h)
        print("full:", n, kl, m)
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    if argv[0] == "--reg":
        print("зарегистрировано новых пар:", register_dev())
        return 0
    return {"--dev": run_dev, "--full": run_full}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
