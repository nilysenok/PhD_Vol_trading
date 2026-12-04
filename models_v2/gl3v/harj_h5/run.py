"""HARJ H5: командная строка. `--register` (до счёта: 7 пар (id, h = 5), sha карточки, кода, входов), `--controls` (контроли на записанных рядах; ничего не пишет),
`--run` (порядок карточки, раздел 3: контроли → dev всех ступеней и допуск → обход снизу вверх с full у очередной допущенной → запись ВЫБОРА до следующего full → full остальных справочно → выходы),
`--check` (только чтение: регистрация раньше рядов, выбор, пересборка выходов из записанных рядов). Неизвестный флаг — отказ без записи (класс № 212 в). Потоки задаёт вызывающий (≤ 2)."""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime

from models_v2.gl3v.common import reestr, wf

from . import crit, ctrl, engine as E, ladder as LD, metrics, out as O, reg, rezultat, rows as R, spec as S

OUTPUTS = ("STUPENI.csv", "RAZLOZHENIE.csv", "GODA.csv", "ZAMENY.csv", "REZULTAT.md", "MANIFEST.json")


def write_series(st: S.Step, window: str, fr) -> None:
    p = S.series_path(st, window)
    if p.exists():
        raise SystemExit(f"ряд {p.name} уже записан (не перезаписывается)")
    S.OUT.mkdir(parents=True, exist_ok=True)
    E.guard_dates(fr).to_parquet(p, index=False)
    p.with_suffix(".json").write_text(json.dumps({"id": st.rid, "step": st.n, "window": window, "fields": list(st.fields), "code_sha": S.code_sha(), "n_rows": len(fr)}, indent=1, ensure_ascii=False))


def write_vybor(st: S.Step, q: float) -> None:
    """Запись ВЫБОРА (время, ступень, число) — до получения следующего числа full."""
    p = S.DOCS / "VYBOR.md"
    if p.exists():
        raise SystemExit("VYBOR.md уже записан (не перезаписывается)")
    S.DOCS.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# Выбор ступени h = 5 (карточка `LESTNICA_SNIZU.md`, раздел 3)\n\nвремя: {datetime.now().isoformat(timespec='seconds')}\nступень: {st.n}\nid: {st.rid}\nМ17 full: {q!r}\n"
                 f"правило: первая снизу допущенная ступень с М17 full ≤ {S.TARGET:.3f} (включительно); full ступеней выше записан после этого файла\n", encoding="utf-8")


def read_vybor() -> dict:
    t = (S.DOCS / "VYBOR.md").read_text(encoding="utf-8")
    g = lambda k: re.search(rf"^{k}: (.+)$", t, re.M).group(1)  # noqa: E731
    return {"time": g("время"), "n": g("ступень"), "q": g("М17 full")}


def pit_all(lad) -> dict:
    """«Закрыто + 1»: обучающие пары якорей на dev и на full для каждого k лестницы (замечания по k)."""
    return {k: E.pit_problems(lad.panel("dev"), k, years=wf.STEPS["dev"]) + E.pit_problems(lad.panel("full"), k, years=wf.STEPS["full"]) for k in sorted({s.k for s in S.TO_COUNT})}


def dev_stage(lad) -> dict:
    """dev всех ступеней и допуск (карточка, раздел 3, п. 1): ряд dev записывается, результат (М17 dev) вносится в реестр; full не открывается. Возвращает {n: {admitted, why}}."""
    pit, adm = pit_all(lad), {}
    for st in S.LADDER:
        try:
            fr = lad.final(st, "dev")
        except E.NotPositive as e:
            adm[st.n] = {"admitted": False, "why": [f"прогноз ≤ 0 после фильтра: {e}"]}
            continue
        why = crit.admission(st, [] if st.ready else pit[st.k], fr)
        adm[st.n] = {"admitted": not why, "why": why}
        if not st.ready:
            write_series(st, "dev", fr)
            reestr.record(st.rid, metrics.m17_of(fr, "dev"), reg.registry(), h=S.H)
    return adm


def run_with(lad, pre_ctrl=ctrl.run_pre, post_ctrl=ctrl.run_post) -> str | None:
    """Порядок карточки: контроли → dev + допуск → обход с записью выбора → контроль К6 → full справочно → выходы. Возвращает выбранную ступень."""
    info = reg.need_registered()
    if any((S.DOCS / f).exists() for f in (*OUTPUTS, "VYBOR.md")):
        raise SystemExit("выходы уже записаны (не перезаписываются)")
    c = pre_ctrl(lad)
    if ctrl.failed(c):
        raise SystemExit("контроль воспроизведения не пройден — стоп:\n" + "\n".join(f"{k}: {c[k]}" for k in ctrl.failed(c)))
    adm = dev_stage(lad)

    def full_of(st: S.Step):
        try:
            fr = lad.final(st, "full")
        except E.NotPositive:
            return None
        if not st.ready:
            write_series(st, "full", fr)
        return metrics.m17_of(fr, "full")

    sel, opened = crit.walk(list(S.LADDER), {n: a["admitted"] for n, a in adm.items()}, full_of, write_vybor)
    c = {**c, **post_ctrl()}
    if ctrl.failed(c):
        raise SystemExit("контроль К6 не пройден — стоп (доклад):\n" + "\n".join(f"{k}: {c[k]}" for k in ctrl.failed(c)))
    for st in S.LADDER:
        if st.n not in opened and adm[st.n]["admitted"]:
            full_of(st)  # справочно, после записи выбора
    write_outputs(info, c, adm, sel.n if sel else None)
    return sel.n if sel else None


def build(lad, man: dict, vyb: dict) -> dict:
    rows = R.rows_from(lad, man["admission"])
    sel = man["selected"]
    tabs = {"STUPENI.csv": O.csv_text(O.stupeni(rows, sel), man["sha"]), "RAZLOZHENIE.csv": O.csv_text(O.razlozhenie(lad, rows), man["sha"]),
            "GODA.csv": O.csv_text(O.goda(lad, sel), man["sha"]), "ZAMENY.csv": O.csv_text(O.zameny(lad, rows), man["sha"])}
    frames = {k: O.read_csv_text(v) for k, v in tabs.items()}
    return {**tabs, "REZULTAT.md": rezultat.rezultat(rows, sel, lad, frames, man, vyb), "MANIFEST.json": json.dumps(man, indent=1, ensure_ascii=False, sort_keys=True)}


def write_outputs(info: dict, c: dict, adm: dict, sel: str | None) -> None:
    man = O.manifest(S.sha_all(), c, info, adm, sel)
    for f, v in build(LD.FileLadder(), man, read_vybor()).items():
        (S.DOCS / f).write_text(v, encoding="utf-8")


def check() -> list:
    """Только чтение. Регистрация раньше рядов; sha кода; выбор = первая снизу прошедшая; VYBOR раньше full ступеней выше выбранной; выходы = пересборка из записанных рядов."""
    bad, rows_reg = [], reg.reg_rows()
    if {r["id"] for r in rows_reg} != {s.rid for s in S.TO_COUNT}:
        return ["не все пары зарегистрированы"]
    files = [p for s in S.TO_COUNT for w in ("dev", "full") for p in [S.series_path(s, w)] if p.exists()]
    t0 = min(r["time"] for r in rows_reg)
    if any(datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") < t0 for p in files):
        bad.append("ряд записан раньше регистрации")
    if any(r["code_sha"] != S.code_sha() and S.code_sha() != reg.after_change() for r in rows_reg):
        bad.append("sha кода не совпадает с зарегистрированным и не назван в CODE_CHANGE.json")
    man = json.loads((S.DOCS / "MANIFEST.json").read_text())
    vyb, lad = read_vybor(), LD.FileLadder()
    rows = R.rows_from(lad, man["admission"])
    bad += crit.verify_selection([r["n"] for r in rows], {r["n"]: r["admitted"] for r in rows}, {r["n"]: r["m17_full"] for r in rows}, vyb["n"])
    if abs(next(r for r in rows if r["n"] == vyb["n"])["m17_full"] - float(vyb["q"])) > 1e-12:
        bad.append("число в VYBOR.md не равно М17 full ряда выбранной ступени")
    order = [s.n for s in S.LADDER]
    tv = os.stat(S.DOCS / "VYBOR.md").st_mtime
    bad += [f"full ступени {s.n} записан раньше VYBOR.md" for s in S.TO_COUNT if order.index(s.n) > order.index(vyb["n"]) and S.series_path(s, "full").exists() and S.series_path(s, "full").stat().st_mtime < tv]
    if man["selected"] != vyb["n"]:
        bad.append("MANIFEST и VYBOR.md называют разные ступени")
    for f, v in build(lad, man, vyb).items():
        if (S.DOCS / f).read_text(encoding="utf-8") != v:
            bad.append(f"{f}: расходится с пересборкой из рядов")
    return bad


def main(argv: list) -> int:
    if argv == ["--register"]:
        print("\n".join(reg.register()))
    elif argv == ["--controls"]:
        c = ctrl.run_pre(LD.Ladder())
        print("\n".join(f"{k}: {v}" for k, v in c.items()))
        return 1 if ctrl.failed(c) else 0
    elif argv == ["--run"]:
        print(run_with(LD.Ladder()))
    elif argv == ["--check"]:
        bad = check()
        print("\n".join(bad) if bad else "HARJ H5: регистрация, выбор, ряды и выходы совпадают с пересборкой: ok")
        return 1 if bad else 0
    else:
        print("использование: --register | --controls | --run | --check", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
