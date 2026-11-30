"""T1 цикл 12: запуск. python3 -W ignore -m models_v2.gl3v.t1c12.run  --reg | nest | dev | full | --check-card | --check-order
--reg — регистрация пар dev ДО расчёта (нужна карточка CARD.md и D0_RETURN.csv); nest — вложение побитно (ничего не пишет); dev — вложение, счёт dev (A2, A1, КЛ по (24), контроли, правило), таблицы, ряды, decision.json
(один раз); full — full принятого на dev (КЛ из decision.json), регистрация непосредственно перед счётом; без принятого — отказ до регистрации. Неизвестная команда — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s import s_calc

from . import eng as E, ret0, spec as S, tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "nest", "dev", "full", "--check-card", "--check-order")
REG_PATH = reestr.REESTR  # тесты подменяют путь (изоляция боевого реестра)


def _note(role: str) -> str:
    return f"role={role};card={S.card_sha()[:8]};seed={S.SEED}"


def _register(i: str, scope: str, role: str) -> bool:
    try:
        reestr.register(i, S.TEAM, S.CYCLE, scope, S.code_sha(), S.card_sha(), note=_note(role), path=REG_PATH, h=S.H22)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def register_dev() -> int:
    if not S.CARD.exists() or not S.D0.exists():
        raise SystemExit("регистрация невозможна: нет карточки или D0_RETURN.csv")
    return sum(_register(i, "dev", role) for i, role in S.dev_items())


def need_registered(ids: list, scope: str) -> None:
    have = {r["id"]: r for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["scope"] == scope and r["h"] == str(S.H22)}
    for i in ids:
        r = have.get(i)
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{i}: не зарегистрирована или код/карточка изменены после регистрации — расчёт не начат")


def record(res: dict) -> None:
    done = {r["id"] for r in reestr.read(REG_PATH) if r["kind"] == "res" and r["h"] == str(S.H22)}
    for i, x in res.items():
        if i not in done:
            reestr.record(i, float(x), path=REG_PATH, h=S.H22)


def snapshot_reg(scope: str) -> pd.DataFrame:
    """Свои строки реестра цикла (reg): N закрытого отчёта берётся отсюда, живой реестр отчёт не читает (№ 178/215)."""
    rows = [{"id": r["id"], "h": int(r["h"]), "scope": r["scope"]} for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["id"].startswith(S.PFX) and r["scope"] == scope]
    return pd.DataFrame(rows).sort_values(["h", "id"]).reset_index(drop=True)


def nest() -> int:
    p = s_calc.panel("dev")
    g = TB.nest_checks(p, "dev")
    ok = all(v == 0.0 for v in g.values())
    print("вложение: побитно" if ok else f"вложение НЕ побитно: {g}", g)
    return 0 if ok else 1


def run_dev() -> int:
    if S.DEC.exists():
        raise SystemExit("decision.json уже записан: повторный счёт dev запрещён (решение — один раз)")
    need_registered([i for i, _ in S.dev_items()], "dev")
    p = s_calc.panel("dev")
    nest_ = TB.nest_checks(p, "dev")
    if any(v != 0.0 for v in nest_.values()):
        raise SystemExit(f"вложение не побитное: {nest_}")
    d0 = pd.read_csv(S.D0)
    b_runs, c_j1b, fact = TB.step_b_runs(d0)
    if b_runs:
        raise SystemExit("ступень (б) к счёту по правилу карточки, но в этом коде не реализована — ничего не записано")
    base = E.j1b(p, "dev")
    T, kl0, fin, picks, res = TB.select22(p, base)
    v = T["dev_variants.csv"]
    key = base[["date", "ticker", "rv", "tp"]]
    ret = TB.return_rows({"HAR-J J1b КЛ0": base} | {f"{n} {picks[n]}": fin[n] for n in S.VARIANTS}, key)
    T["dev_return.csv"] = pd.DataFrame(ret).round(6)
    T["dev_reg.csv"] = snapshot_reg("dev")
    sel_ = next((r["variant"] for _, r in v.iterrows() if r["selected"]), None)
    dec = {"selected": sel_, "accepted": [r["variant"] for _, r in v.iterrows() if r["variant"] in S.VARIANTS and str(r["accepted"]) == "True"], "picks": picks,
           "step_b": {"runs": b_runs, "coef_J1b": c_j1b, "fact": fact, "gap": fact - c_j1b, "threshold": S.FACT_COEF_GAP}, "nest": nest_, "n_dates_grid": int(p["date"].nunique()), "seed": S.SEED,
           "code_sha": S.code_sha(), "card_sha": S.card_sha(), "m17_base": float(m17_of(base, base)), "goal": S.GOAL}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for name, df in T.items():
        (S.DOCS / name).write_text(render.csv_text(df), encoding="utf-8")
    S.OUT.mkdir(parents=True, exist_ok=True)
    for n in S.VARIANTS:
        kl0[n][["date", "ticker", "rv", "tp", "f"]].to_parquet(S.series_path(n, "KL0", "dev"), index=False)
        if picks[n] != "KL0":
            fin[n][[c for c in ("date", "ticker", "rv", "tp", "f", "c") if c in fin[n].columns]].to_parquet(S.series_path(n, picks[n], "dev"), index=False)
    S.DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)), encoding="utf-8")
    record(res)
    print("выбран:", sel_, "| принятые:", dec["accepted"], "| КЛ:", picks, "| ступень (б):", "считается" if b_runs else "не считается (правило карточки)")
    return 0


def m17_of(base: pd.DataFrame, alt: pd.DataFrame) -> float:
    from models_v2.gl3v.t1c8.c8_tables import m17_dev
    return m17_dev(base, alt)


def run_full() -> int:
    if not S.DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 1
    dec = json.loads(S.DEC.read_text(encoding="utf-8"))
    if not dec["selected"]:
        print("full не считается: ни один вариант не принят на dev")
        return 1
    from models_v2.gl3v.t1c10 import c10_simp as P10
    name, kl = dec["selected"], dec["picks"][dec["selected"]]
    fid = S.full_id(name)
    _register(fid, "full", "full")
    need_registered([fid], "full")
    p = s_calc.panel("full")
    base, s = E.j1b(p, "full"), E.series(p, name, "full")
    sel_ = s if kl == "KL0" else P10.calibrate(s, S.H22, kl)
    row, years, ticks = P10.full_row(name, S.H22, kl, sel_, [base])
    for fn, df in (("full_row.csv", pd.DataFrame([row])), ("full_years.csv", pd.DataFrame(years)), ("full_tick.csv", pd.DataFrame(ticks)), ("full_reg.csv", snapshot_reg("full"))):
        (S.DOCS / fn).write_text(render.csv_text(df), encoding="utf-8")
    sel_[[c for c in ("date", "ticker", "rv", "tp", "f", "c") if c in sel_.columns]].to_parquet(S.series_path(name, kl, "full"), index=False)
    record({fid: row["m17_full"]})
    print("full:", name, kl, row["m17_full"], "база", row["m17_base_full"])
    return 0


def check_card() -> int:
    rows = [r for r in reestr.read(REG_PATH) if r["id"].startswith(S.PFX) and r["kind"] == "reg"]
    bad = [r["id"] for r in rows if r["params_sha"] != S.card_sha()]
    print(f"строк {S.PFX}* в реестре: {len(rows)}; sha карточки не совпал у: {bad if bad else 0}")
    return 0 if rows and not bad else 1


def check_order() -> int:
    """Регистрация раньше рядов: время записи ряда (mtime) позже времени регистрации его пары; карточка раньше строк."""
    import datetime as dt
    regs = {r["id"]: r for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["id"].startswith(S.PFX)}
    sec = lambda p: dt.datetime.fromtimestamp(p.stat().st_mtime).replace(microsecond=0)  # noqa: E731  время реестра — с точностью до секунды
    bad = []
    for n in S.VARIANTS:
        for kl in ("KL0",) + S.KLS:
            p = S.series_path(n, kl, "dev")
            r = regs.get(f"{S.PFX}{n}.{kl}")
            if p.exists() and (r is None or sec(p) < dt.datetime.fromisoformat(r["time"])):
                bad.append(p.name)
    if S.CARD.exists() and any(sec(S.CARD) > dt.datetime.fromisoformat(r["time"]) for r in regs.values()):
        bad.append("карточка изменена после регистрации")
    print("нарушений порядка:", bad if bad else 0)
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("команды:", *FLAGS)
        return 2
    if argv[0] == "--reg":
        print("зарегистрировано новых пар:", register_dev())
        return 0
    return {"nest": nest, "dev": run_dev, "full": run_full, "--check-card": check_card, "--check-order": check_order}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
