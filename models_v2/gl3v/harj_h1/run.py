"""HARJ-H1: командная строка в порядке разд. 3 карточки. `--register` (пять пар до счёта) → `--dev` (dev всех ступеней, контроль воспроизведения 1в и 2, допуск, результаты в реестр) →
`--walk` (обход снизу вверх; выбор пишется в VYBOR.md ДО следующего числа full) → `--rest` (full остальных ступеней — справочно) → `--out` (таблицы и REZULTAT.md).
Проверки только читают: `--reg-check`, `--out-check`. Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
from datetime import datetime

import pandas as pd

from models_v2.gl3v.t1 import engine

from . import calc, ctl, metr, reg, spec as S, walk as W

DEV, WALK_JSON, VYBOR, BEFORE = S.OUT / "DEV.json", S.OUT / "WALK.json", S.DOCS / "VYBOR.md", S.OUT / "REG_BEFORE.json"
OWN = ("1a", "1b", "1v", "2", "3", "4", "5")  # считает этот код (1в и 2 — контроль воспроизведения)


def _dflt(o):
    """Сериализация numpy-значений в JSON."""
    return o.tolist() if hasattr(o, "tolist") else float(o)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def cmd_register() -> list:
    S.OUT.mkdir(parents=True, exist_ok=True)
    if BEFORE.exists():
        raise SystemExit("регистрация уже выполнялась (REG_BEFORE.json есть)")
    before = reg.counts()
    ids = reg.register_all()
    BEFORE.write_text(json.dumps({**before, "time": _now()}, indent=1), encoding="utf-8")
    return ids


def _compute(p: pd.DataFrame, n: str, window: str) -> tuple:
    """Ряд ступени: свой расчёт (OWN) или готовый ряд (6); контроль воспроизведения для 1в и 2 — отказ до любой записи."""
    if n == "6":
        return ctl.saved("6", window), {}
    fr, info = calc.series_of(p, S.BY_N[n], window)
    if n in ("1v", "2"):
        c = ctl.compare(metr.clip(fr, window), ctl.saved(n, window))
        if not c["ok"]:
            raise SystemExit(f"контроль воспроизведения провален: {n} {window}: {c}")
        info["control"] = c
    return fr, info


def _write_series(n: str, window: str, fr: pd.DataFrame) -> None:
    if n == "6":
        return
    S.OUT.mkdir(parents=True, exist_ok=True)
    fr.to_parquet(S.series_path(n, window), index=False)


def cmd_dev() -> list:
    reg.need_registered()
    if DEV.exists():
        raise SystemExit("dev уже считался (DEV.json есть)")
    p = engine.panel("dev")
    res = {n: _compute(p, n, "dev") for n in [s.n for s in S.STEPS]}  # весь счёт dev — до первой записи
    steps, lines = {}, []
    for s in S.STEPS:
        fr, info = res[s.n]
        q = metr.m17_of(fr, "dev")
        if s.n in S.RECORDED:
            rc = ctl.recorded_check(s.n, "dev", q)
            lines.append(f"{s.name} dev: М17 {q:.8f}, записано {rc['recorded']:.6f}, |Δ| = {rc['abs_diff']:.1e}")
            if not rc["ok"]:
                raise SystemExit(f"контроль записанного числа провален: {rc}")
        adm = W.admission(s, fr, True, True)
        steps[s.n] = {"m17_dev": q, "admission": adm, "anchors": {str(a): v for a, v in info.items() if a != "control"}, "control": info.get("control")}
        lines.append(f"{s.name}: М17 dev {q:.8f}, допущена: {adm['admitted']}")
    for s in S.STEPS:
        _write_series(s.n, "dev", res[s.n][0])
    for s in S.MINE:
        reg.record(s, steps[s.n]["m17_dev"])
    DEV.write_text(json.dumps({"time": _now(), "steps": steps, "reg_after_dev": reg.counts()}, indent=1, default=_dflt), encoding="utf-8")
    return lines


def _full_runner(p: pd.DataFrame, store: dict):
    def full_of(s: S.Step) -> float:
        fr, info = _compute(p, s.n, "full")
        _write_series(s.n, "full", fr)
        q = metr.m17_of(fr, "full")
        if s.n in S.RECORDED:
            rc = ctl.recorded_check(s.n, "full", q)
            if not rc["ok"]:
                raise SystemExit(f"контроль записанного числа full провален: {rc}")
            info["recorded_check"] = rc
        store[s.n] = {"m17_full": q, "time": _now(), "info": {k: v for k, v in info.items()}}
        return q
    return full_of


def _save_walk(store: dict, chosen: str | None, role: dict) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    WALK_JSON.write_text(json.dumps({"chosen": chosen, "role": role, "full": store}, indent=1, default=_dflt), encoding="utf-8")


def _write_vybor(s: S.Step, q: float, store: dict) -> None:
    """Запись выбора ДО следующего числа full: время, ступень, число; какие full уже посчитаны."""
    S.DOCS.mkdir(parents=True, exist_ok=True)
    seen = ", ".join(f"{S.BY_N[n].name} {v['m17_full']:.6f}" for n, v in store.items())
    VYBOR.write_text(f"# Выбор ступени h = 1\n\nВремя записи: {_now()} (по `date` Мака).\n\n**Выбрана ступень {s.name} ({s.id}); М17 full = {q:.6f} ≤ цели {S.GOAL}.**\n\n"
                     f"Правило карточки (разд. 3): первая снизу допущенная ступень, прошедшая ворота «М17 full ≤ {S.GOAL}». Full на момент записи посчитан только у ступеней обхода: {seen}.\n"
                     f"Full ступеней выше выбранной на этот момент не считался; их числа — справочно, для разложения пути, и на выбор не влияют.\n", encoding="utf-8")


def cmd_walk() -> list:
    if not DEV.exists():
        raise SystemExit("нет DEV.json: сначала --dev")
    if VYBOR.exists() or WALK_JSON.exists():
        raise SystemExit("обход уже выполнялся")
    dev, store = json.loads(DEV.read_text()), {}
    p = engine.panel("full")
    full_of = _full_runner(p, store)
    chosen, done = W.walk(list(S.STEPS), full_of, S.GOAL, lambda s, q: _write_vybor(s, q, store), lambda s: dev["steps"][s.n]["admission"]["admitted"])
    if chosen is None:
        S.DOCS.mkdir(parents=True, exist_ok=True)
        VYBOR.write_text(f"# Выбор ступени h = 1\n\nВремя записи: {_now()}.\n\n**Ни одна допущенная ступень не прошла ворота М17 full ≤ {S.GOAL}.**\n", encoding="utf-8")
    _save_walk(store, chosen.n if chosen else None, {n: "ворота" for n in store})
    return [f"{S.BY_N[n].name}: М17 full {q:.8f}" for n, q in done.items()] + [f"выбрана: {chosen.name if chosen else 'нет'}"]


def cmd_rest() -> list:
    if not VYBOR.exists() or not WALK_JSON.exists():
        raise SystemExit("нет записи выбора (VYBOR.md): full остальных ступеней до неё не считается")
    w = json.loads(WALK_JSON.read_text())
    if len(w["full"]) == len(S.STEPS):
        raise SystemExit("full остальных ступеней уже считался")
    store, role = dict(w["full"]), dict(w["role"])
    p = engine.panel("full")
    full_of = _full_runner(p, store)
    for s in S.STEPS:
        if s.n not in store:
            full_of(s)
            role[s.n] = "справочно, на выбор не влияет"
    _save_walk(store, w["chosen"], role)
    return [f"{S.BY_N[n].name}: М17 full {v['m17_full']:.8f} ({role[n]})" for n, v in store.items()]


def main(argv: list) -> int:
    from . import report  # noqa: PLC0415

    cmds = {"--register": cmd_register, "--dev": cmd_dev, "--walk": cmd_walk, "--rest": cmd_rest, "--out": report.cmd_out}
    checks = {"--reg-check": (reg.check, "зарегистрировано до счёта, результаты записаны: ok"), "--out-check": (report.check, "таблицы пересчитываются из рядов и совпадают: ok")}
    if len(argv) == 1 and argv[0] in cmds:
        print("\n".join(cmds[argv[0]]()))
        return 0
    if len(argv) == 1 and argv[0] in checks:
        bad = checks[argv[0]][0]()
        print("\n".join(bad) if bad else checks[argv[0]][1])
        return 1 if bad else 0
    print("использование: " + " | ".join(list(cmds) + list(checks)), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
