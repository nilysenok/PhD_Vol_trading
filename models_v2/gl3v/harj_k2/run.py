"""HARJ-K2: командная строка в порядке карточки круга 2. `--scan` (скан панели до 31.12.2025, SKAN.csv) → `--register` (14 пар до счёта) → `--dev` (dev всех ступеней, допуск, контроль воспроизведения круга 1,
результаты в реестр) → `--walk` (обход снизу вверх по каждому горизонту; выбор пишется в K2/H*/VYBOR.md ДО full ступеней выше) → `--rest` (full остальных справочно, контроль full) → `--out` (таблицы, REZULTAT.md).
Только чтение: `--check`. Потоки задаёт вызывающий (OMP_NUM_THREADS=2). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
from datetime import datetime

import pandas as pd

from models_v2.gl3v.harj_h1 import ctl, metr
from models_v2.gl3v.harj_h5 import ladder as L5

from . import core, reg, spec as S, walk as W

DEV, WALK, CONTROL, BEFORE = "DEV.json", "WALK.json", "CONTROL.json", "REG_BEFORE.json"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _dflt(o):
    return o.tolist() if hasattr(o, "tolist") else float(o)


def _save(name: str, obj: dict) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    (S.OUT / name).write_text(json.dumps(obj, indent=1, default=_dflt, ensure_ascii=False), encoding="utf-8")


def _load(name: str) -> dict:
    return json.loads((S.OUT / name).read_text(encoding="utf-8"))


def circle1(st: S.St, window: str) -> pd.DataFrame:
    """Ряд круга 1 ступени (только чтение), строки окна."""
    p = S.circle1_path(st, window)
    d = L5.read_series(p) if st.h == 5 else pd.read_parquet(p).assign(date=lambda x: pd.to_datetime(x["date"]), tp=lambda x: pd.to_datetime(x["tp"]))
    return metr.clip(d, window)


def vs_circle1(fr: pd.DataFrame, st: S.St, window: str) -> dict:
    """Сверка ряда с рядом круга 1: ключи, rv, t⁺ и максимальное относительное расхождение f (допуск 1e-9)."""
    return ctl.compare(metr.clip(fr, window), circle1(st, window))


def cmd_scan() -> list:
    from . import out  # noqa: PLC0415

    days, counts = core.scan_days(), [r for h in S.HORIZONS for r in core.excluded_counts(h)]
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "SKAN.csv").write_text(out.skan_csv(days, counts), encoding="utf-8")
    first = f"скан до {S.LAST_DATE}: дней с дефектом {len(days)}: " + "; ".join(f"{r.ticker} {r.date.date()} (цена {r.close_prev:g} → {r.close:g}, ×{r.ratio:.2f}, RV дня {r.rv:.4f})" for r in days.itertuples())
    return [first] + [f"h{c['h']} якорь {c['anchor']}: обучающих пар {c['train_pairs']}, исключено {c['excluded']}" for c in counts]


def cmd_register() -> list:
    S.OUT.mkdir(parents=True, exist_ok=True)
    if (S.OUT / BEFORE).exists():
        raise SystemExit("регистрация уже выполнялась (REG_BEFORE.json есть)")
    before = reg.counts()
    ids = reg.register_all()
    _save(BEFORE, {**before, "time": _now(), "sha": {"code": S.code_sha(), "card": S.card_sha(), "inputs": S.inputs_sha()}})
    return ids


def _dev_step(st: S.St) -> dict:
    """Ряд dev ступени (с исключением), контроль (без исключения = круг 1) и ключи; всё в памяти, без записи."""
    try:
        fr, info = core.series(st, "dev", True)
    except core.PitError as e:
        return {"error": str(e)}
    off, _ = core.series(st, "dev", False)
    return {"fr": fr, "info": info, "control": vs_circle1(off, st, "dev"), "keys": vs_circle1(fr, st, "dev")}


def cmd_dev() -> list:
    reg.need_registered()
    if (S.OUT / DEV).exists():
        raise SystemExit("dev уже считался (DEV.json есть)")
    res = {st.id: _dev_step(st) for st in S.ALL}  # весь счёт dev — до первой записи
    steps, lines = {}, []
    for st in S.ALL:
        r = res[st.id]
        if "error" in r:
            steps[st.id] = {"admission": {"admitted": False, "error": r["error"]}}
            lines.append(f"{st.name}: не допущена: {r['error']}")
            continue
        adm = W.admission(st, r["fr"], True)
        ctl_ok = bool(r["control"]["ok"] and r["keys"]["keys_equal"] and r["keys"]["rv_equal"] and r["keys"]["tp_equal"])
        adm["control_dev"], adm["admitted"] = ctl_ok, bool(adm["admitted"] and ctl_ok)
        q = metr.m17_of(r["fr"], "dev")
        steps[st.id] = {"m17_dev": q, "admission": adm, "anchors": {str(a): v for a, v in r["info"].items()}, "control": r["control"], "keys_vs_circle1": r["keys"]}
        lines.append(f"{st.name}: М17 dev {q:.8f}, допущена {adm['admitted']}, контроль круга 1 max_rel_f {r['control']['max_rel_f']:.1e}")
    S.OUT.mkdir(parents=True, exist_ok=True)
    for st in S.ALL:
        if "fr" in res[st.id]:
            res[st.id]["fr"].to_parquet(S.series_path(st.h, st.n, "dev"), index=False)
            reg.record(st, steps[st.id]["m17_dev"])
    _save(DEV, {"time": _now(), "steps": steps, "reg_after_dev": reg.counts()})
    return lines


def _write_vybor(h: int, st: S.St | None, q: float | None, seen: dict) -> None:
    """Запись выбора ДО следующего числа full: время, ступень, число; какие full уже посчитаны."""
    p = S.DOCS / f"H{h}" / "VYBOR.md"
    if p.exists():
        raise SystemExit(f"{p.name} h{h} уже записан (не перезаписывается)")
    p.parent.mkdir(parents=True, exist_ok=True)
    head = f"# Выбор ступени круга 2, h = {h}\n\nВремя записи: {_now()} (по `date` Мака).\n\n"
    if st is None:
        p.write_text(head + f"**Ни одна допущенная ступень не прошла ворота М17 full ≤ {S.GOAL[h]}.**\n", encoding="utf-8")
        return
    done = ", ".join(f"{S.BY_ID[i].name} {v:.6f}" for i, v in seen.items())
    p.write_text(head + f"**Выбрана ступень {st.name} ({st.id}); М17 full = {q:.6f} ≤ цели {S.GOAL[h]}.**\n\nПравило карточки (круг 1, разд. 3; круг 2, разд. 4): первая снизу допущенная ступень, прошедшая ворота "
                 f"«М17 full ≤ {S.GOAL[h]}». Full на момент записи посчитан только у ступеней обхода: {done}. Full ступеней выше выбранной на этот момент не считался; их числа — справочно и на выбор не влияют.\n", encoding="utf-8")


def _full_step(st: S.St, store: dict) -> float:
    fr, info = core.series(st, "full", True)
    S.OUT.mkdir(parents=True, exist_ok=True)
    fr.to_parquet(S.series_path(st.h, st.n, "full"), index=False)
    q = metr.m17_of(fr, "full")
    store[st.id] = {"m17_full": q, "time": _now(), "anchors": {str(a): v for a, v in info.items()}, "keys_vs_circle1": vs_circle1(fr, st, "full")}
    return q


def cmd_walk() -> list:
    if not (S.OUT / DEV).exists():
        raise SystemExit("нет DEV.json: сначала --dev")
    if (S.OUT / WALK).exists() or any((S.DOCS / f"H{h}" / "VYBOR.md").exists() for h in S.HORIZONS):
        raise SystemExit("обход уже выполнялся")
    dev, store, chosen, lines = _load(DEV), {}, {}, []
    for h in S.HORIZONS:
        adm = {s.n: dev["steps"][s.id]["admission"]["admitted"] for s in S.STEPS[h]}
        seen = lambda h=h: {i: v["m17_full"] for i, v in store.items() if S.BY_ID[i].h == h}  # noqa: E731
        sel, done = W.choose(S.STEPS[h], adm, lambda s: _full_step(s, store), S.GOAL[h], lambda s, q: _write_vybor(h, s, q, seen()))
        if sel is None:
            _write_vybor(h, None, None, {})
        chosen[str(h)] = sel.id if sel else None
        lines += [f"h{h} {S.by(h, n).name}: М17 full {q:.8f}" for n, q in done.items()] + [f"h{h} выбрана: {sel.name if sel else 'нет'}"]
    _save(WALK, {"chosen": chosen, "full": store, "time": _now()})
    return lines


def cmd_rest() -> list:
    if not (S.OUT / WALK).exists() or not all((S.DOCS / f"H{h}" / "VYBOR.md").exists() for h in S.HORIZONS):
        raise SystemExit("нет записи выбора (VYBOR.md): full остальных ступеней до неё не считается")
    w = _load(WALK)
    if (S.OUT / CONTROL).exists():
        raise SystemExit("full остальных ступеней уже считался")
    store = dict(w["full"])
    for st in S.ALL:
        if st.id not in store:
            _full_step(st, store)
    control = {}
    for st in S.ALL:  # контроль full: код без исключения воспроизводит ряд круга 1; коэффициенты круга 1 для KOEF.csv
        off, info = core.series(st, "full", False)
        control[st.id] = {"compare": vs_circle1(off, st, "full"), "anchors": {str(a): v for a, v in info.items()}, "m17_full_circle1": metr.m17_of(circle1(st, "full"), "full")}
    _save(WALK, {**w, "full": store, "rest_time": _now()})
    _save(CONTROL, control)
    return [f"{S.BY_ID[i].name}: М17 full {v['m17_full']:.8f}; контроль круга 1 ok {control[i]['compare']['ok']}" for i, v in store.items()]


def main(argv: list) -> int:
    from . import out  # noqa: PLC0415

    cmds = {"--scan": cmd_scan, "--register": cmd_register, "--dev": cmd_dev, "--walk": cmd_walk, "--rest": cmd_rest, "--out": out.cmd_out}
    if len(argv) == 1 and argv[0] in cmds:
        print("\n".join(cmds[argv[0]]()))
        return 0
    if argv == ["--check"]:
        bad = reg.check() + out.check()
        print("\n".join(bad) if bad else "HARJ K2: регистрация, ряды, выбор и таблицы совпадают с пересборкой: ok")
        return 1 if bad else 0
    print("использование: " + " | ".join(list(cmds) + ["--check"]), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
