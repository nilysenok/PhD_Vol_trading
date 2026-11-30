"""T1 цикл 11: запуск. python3 -W ignore -m models_v2.gl3v.t1c11.c11_run --reg | --dev | --full | --plateau
--reg — регистрация 22 пар dev ДО расчёта (нужна карточка CARD.md); --dev — вложения, счёт dev (D1, P3, Q1, L1, D0, JL, контроли, G3), таблицы, ряды, decision.json;
--full — full принятых (decision.json), регистрация непосредственно перед счётом, КЛ из decision.json; без принятых — отказ ДО регистрации;
--plateau — плато соседей принятых кандидатов (регистрация перед счётом); без принятых — отказ без записи. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s import s_calc

from . import c11_full as FU, c11_spec as S, c11_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")  # ложные FP-флаги numpy 2.0.2 + Accelerate: предупреждения есть на конечных входах (проверено: `X @ b` при X, b ~ N(0,1) даёт те же три, результат = einsum до 1e-15)
FLAGS = ("--reg", "--dev", "--full", "--plateau")
DEC = S.DOCS / "decision.json"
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


def record(res: dict, h: int = S.H) -> None:
    done = {(r["id"], r["h"]) for r in reestr.read(REG_PATH) if r["kind"] == "res"}
    for i, x in res.items():
        if (i, str(h)) not in done:
            reestr.record(i, float(x), path=REG_PATH, h=h)


def _jsonable(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def snapshot_reg(scope: str) -> pd.DataFrame:
    """Снимок своих строк реестра цикла (reg) в scope: N закрытого отчёта берётся отсюда, живой реестр отчёт не читает (№ 178/215)."""
    rows = [{"id": r["id"], "h": int(r["h"]), "scope": r["scope"]} for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["id"].startswith(S.PFX) and r["scope"] == scope]
    return pd.DataFrame(rows, columns=["id", "h", "scope"]).sort_values(["h", "id"]).reset_index(drop=True)


def write_tables(T: dict) -> None:
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for name, df in T.items():
        (S.DOCS / name).write_text(render.csv_text(df), encoding="utf-8")


def save_series(ser: dict, window: str) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    for (name, kl), df in ser.items():
        df[[c for c in ("date", "ticker", "rv", "tp", "f", "c") if c in df.columns]].to_parquet(S.series_path(name, kl, window), index=False)


def run_dev() -> int:
    need_registered([(i, h) for i, h, _ in S.dev_items()], "dev")
    p = s_calc.panel("dev")
    base = TB.b0_frame("dev")
    nest = TB.nest_checks(p, "dev", base)
    if not TB.nest_ok(nest):
        raise SystemExit(f"вложение вне допуска: {nest}")
    inp = {"n_rows": len(p), "n_tickers": int(p["ticker"].nunique()), "last_date": str(p["date"].max().date()), "n_rv_le0": int((p["rv"] <= 0).sum()), "n_rv_nan": int(p["rv"].isna().sum())}
    T, alts, rows = TB.select(p, base)
    v = T["dev_variants.csv"]
    step, vj, krows, years, ticks, ser3, res3 = TB.simplify(p, base, alts["J1b"])
    res = {S.PFX + r["variant"]: r["M17"] for _, r in v.iterrows() if r["variant"] != "J1b"} | {S.PFX + f"CU-{n}": float(g["M17"].mean()) for n, g in T["dev_draws.csv"].groupby("variant")} | res3
    acc = [r["variant"] for r in rows if r["variant"] in S.SELECT and r.get("accepted") is True]
    dec = {"select": {"selected": next((r["variant"] for r in rows if r.get("selected") and r["variant"] in S.SELECT), None), "accepted": acc, "n_dates_grid": int(p["date"].nunique()), "seed": S.SEED},
           "g3": {"step": step, "vs_j1b": vj, "recommended": "G3" if step["passed"] else None, "replaces_j1b": bool(step["passed"] and vj["passed"])},
           "nest": nest, "code_sha": S.code_sha(), "card_sha": S.card_sha()}
    T |= {"dev_inputs.csv": pd.DataFrame([inp | {f"nest_{k}": x for k, x in nest.items()}]), "dev_simp.csv": pd.DataFrame([step, vj]), "dev_kl.csv": pd.DataFrame(krows),
          "dev_simp_years.csv": pd.DataFrame(years), "dev_simp_tick.csv": pd.DataFrame(ticks), "dev_reg.csv": snapshot_reg("dev")}
    write_tables(T)
    save_series({(n, "KL0"): a for n, a in alts.items() if n != "J1b"} | ser3, "dev")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=_jsonable), encoding="utf-8")
    record(res)
    print("выбран:", dec["select"]["selected"], "| принятые:", acc, "| G3 прошла (42):", step["passed"], "| заменяет J1b:", dec["g3"]["replaces_j1b"])
    return 0


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 1
    items = FU.todo(json.loads(DEC.read_text(encoding="utf-8")))
    if not items:
        print("full не считается: ни один кандидат не принят на dev")
        return 1
    pairs = [(S.full_id(n), S.H) for n, _ in items]
    for i, h in pairs:
        _register(i, h, "full", "full")
    need_registered(pairs, "full")
    T, ser = FU.compute(items)
    T["full_reg.csv"] = snapshot_reg("full")
    write_tables(T)
    save_series(ser, "full")
    rows = T["full_rows.csv"].set_index("cand")
    for (i, h), (n, kl) in zip(pairs, items):
        record({i: float(rows.loc[n, "m17_full"])}, h)
        print("full:", n, kl, float(rows.loc[n, "m17_full"]))
    return 0


def run_plateau() -> int:
    if not DEC.exists():
        print("плато не считается: нет decision.json")
        return 1
    acc = [v for v in json.loads(DEC.read_text(encoding="utf-8"))["select"]["accepted"] if v in S.SELECT]
    if not acc:
        print("плато не считается: ни один кандидат не принят на dev")
        return 1
    items = S.plateau_items(acc)
    for i, h, role in items:
        _register(i, h, "dev", role)
    need_registered([(i, h) for i, h, _ in items], "dev")
    p = s_calc.panel("dev")
    T = TB.plateau(p, TB.b0_frame("dev"), acc)
    write_tables({"dev_plateau.csv": T})
    record({f"{S.PFX}{r['cand']}.{r['point']}": r["M17"] for _, r in T.iterrows() if r["point"] != "point"})
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    if argv[0] == "--reg":
        print("зарегистрировано новых пар:", register_dev())
        return 0
    return {"--dev": run_dev, "--full": run_full, "--plateau": run_plateau}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
