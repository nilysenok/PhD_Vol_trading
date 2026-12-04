"""LEST HJ5: командная строка. `--register` (до счёта: 5 новых ступеней + 8 вариантов `.0`, sha карточки, кода и входов), `--controls` (контроли готовых ступеней, без новых результатов),
`--run` (счёт dev всех ступеней, ленивый full, В2 + справочные В1, В3, запись рядов, результатов в реестр и выходов), `--check` (только чтение: пересборка выходов из рядов).
Неизвестный флаг — отказ без записи (класс № 212 в). Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg

from . import calc, crit, ctrl, out, spec as S, tab

OUTPUTS = ("STUPENI.csv", "RESHENIE.csv", "GODA_BUMAGI.csv", "REZULTAT.md", "MANIFEST.json")
NOTES = ["сырая панель проекта (`common.data.load('full')`) доходит до 02.2026; пакет обрезает её по дате ≤ 31.12.2025 сразу после загрузки (ряды совпадают побитно с прежними: проверено на S1); сам загрузчик — закрытый код и читает файл целиком",
         "цели пар поздних дат 2025 года лежат в январе 2026 (колонка tp ≤ 12.01.2026): так определён full проекта (М17 2017–2025 по дате прогноза); новых чтений 2026 нет",
         "сырые ряды E2P6k0 и E1k0 на full — f / c из рядов с КЛ1 (как `fix_h_s2`); dev — файлы KL0.dev; обучения не было",
         "В3 считается против точной E1 (определение §3.4); карточка называет эти числа «не считались» — теперь посчитаны, справочно",
         "full считается лениво: у ступени — только если его ещё ждёт нерешённый критерий (В2, В1, В3); остальные — «не считался»",
         "дополнительные выходы к четырём заданным: GODA_BUMAGI.csv (потери по годам и бумагам) и MANIFEST.json (sha, контроли, реестр)"]


def registry():
    return S.REGISTRY or reestr.REESTR


def pairs() -> int:
    return len({(r["id"], r.get("h")) for r in reestr.read(registry()) if r["kind"] == "reg"})


def sha_all() -> dict:
    return {"code": S.code_sha(), "card": S.card_sha(), "inputs": S.inputs_sha()}


def params_sha(st: S.Step) -> str:
    return reg.sha_obj({"id": st.rid, "kind": st.kind, "kl": st.kl, "cfg": asdict(S.cfg_of(st.raw))})


def reg_rows() -> list:
    return [r for r in reestr.read(registry()) if r["kind"] == "reg" and r["id"] in {s.rid for s in S.NEW_IDS} and r.get("h") == str(S.H)]


def register() -> list:
    if not S.CARD.exists():
        raise SystemExit("нет карточки LESTNICA.md — регистрация до карточки запрещена")
    if S.OUT.exists() and any(S.OUT.glob("*.parquet")):
        raise SystemExit("ряды уже есть: регистрация только до рядов")
    sha, n0, p0 = sha_all(), reestr.n_program(registry()), pairs()
    for st in S.NEW_IDS:
        reestr.register(st.rid, S.TEAM, S.CYCLE, "dev", sha["code"], params_sha(st), f"LEST HJ5 {st.name}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}; КЛ0", path=registry(), h=S.H)
    S.OUT.mkdir(parents=True, exist_ok=True)
    (S.OUT / "REGISTRATION.json").write_text(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "sha": sha, "pairs_before": p0, "pairs_after": pairs(), "n_before": n0, "n_after": reestr.n_program(registry())}, indent=1))
    return [s.rid for s in S.NEW_IDS]


def need_registered() -> dict:
    rows, sha = reg_rows(), sha_all()
    if {r["id"] for r in rows} != {s.rid for s in S.NEW_IDS}:
        raise SystemExit("не все пары зарегистрированы до счёта")
    if any(r["code_sha"] != sha["code"] for r in rows):
        raise SystemExit("sha кода изменился после регистрации — расчёт остановлен (доложить)")
    if any(f"карточка {sha['card'][:16]}" not in r["note"] for r in rows):
        raise SystemExit("карточка изменена после регистрации — расчёт остановлен (доложить)")
    return json.loads((S.OUT / "REGISTRATION.json").read_text())


def write_series(eng: calc.Engine, rows: list) -> list:
    todo = []
    for st in S.LADDER:
        if st.kind in ("base", "exact"):
            continue
        r = next(x for x in rows if x["name"] == st.name)
        for w in ("dev", "full"):
            if w == "dev" or r["full_computed"]:
                todo.append((st, w, eng.final(st, w), r))
    if any(S.series_path(st, w).exists() for st, w, _, _ in todo):
        raise SystemExit("ряд уже записан (не перезаписывается)")
    sha, paths = sha_all(), []
    for st, w, fr, r in todo:
        calc.guard_dates(fr)
        p = S.series_path(st, w)
        fr.to_parquet(p, index=False)
        p.with_suffix(".json").write_text(json.dumps({"id": st.rid, "name": st.name, "stage": w, "kl": r["kl"], "cfg": asdict(S.cfg_of(st.raw)), "code_sha": sha["code"], "n_rows": len(fr)}, indent=1, sort_keys=True))
        paths.append(str(p))
    return paths


def build_outputs(rows: list, picks: dict, sha: dict, c: dict, n_reg: dict) -> dict:
    return {"STUPENI.csv": out.stupeni_frame(rows), "RESHENIE.csv": out.reshenie_frame(rows, picks), "GODA_BUMAGI.csv": out.goda_frame(rows),
            "REZULTAT.md": out.rezultat_text(rows, picks, sha, c, n_reg, NOTES), "MANIFEST.json": out.manifest(sha, c, n_reg, picks)}


def run() -> dict:
    reg0 = need_registered()
    if any((S.RESULT / f).exists() for f in OUTPUTS):
        raise SystemExit("выходы уже записаны (не перезаписываются)")
    eng = calc.Engine()
    c = ctrl.run_all(eng)
    if ctrl.failed(c):
        raise SystemExit("контроль воспроизведения не пройден — стоп:\n" + "\n".join(f"{k}: {c[k]}" for k in ctrl.failed(c)))
    rows = tab.dev_rows(eng)
    picks = crit.walk(rows, tab.full_of(eng))
    write_series(eng, rows)
    for st in S.NEW_IDS:
        reestr.record(st.rid, next(r for r in rows if r["name"] == st.name)["m17_dev"], registry(), h=S.H)
    n_reg = {"before": reg0["pairs_before"], "after": pairs(), "n_before": reg0["n_before"], "n_after": reestr.n_program(registry())}
    sha, outs = sha_all(), build_outputs(rows, picks, sha_all(), c, n_reg)
    S.RESULT.mkdir(parents=True, exist_ok=True)
    for f, v in outs.items():
        (S.RESULT / f).write_text(out.header(sha) + v.to_csv(index=False) if f.endswith(".csv") else v)
    return picks


CTRL_ORDER = ("К1 ", "К2 S1", "К2 L1", "К3 ", "К4 ")


def after_change() -> str | None:
    """sha кода после единственной правки пути проверки, сделанной ПОСЛЕ регистрации и счёта (`CODE_CHANGE.json` рядом с рядами; числа выходов не затронуты)."""
    p = next((q for q in (S.OUT / "CODE_CHANGE_KOR.json", S.OUT / "CODE_CHANGE_V1.json", S.OUT / "CODE_CHANGE.json") if q.exists()), S.OUT / "CODE_CHANGE.json")  # Ж-348: v1.py, v1tab.py; Ж-349: kor.py, kor_tab.py; расчётный путь В2 не менялся
    return json.loads(p.read_text())["after"] if p.exists() else None


def check() -> list:
    """Только чтение: регистрация раньше рядов, sha, даты ≤ 2025, выходы совпадают с пересборкой из записанных рядов."""
    bad, rows_reg = [], reg_rows()
    if {r["id"] for r in rows_reg} != {s.rid for s in S.NEW_IDS}:
        return ["не все пары зарегистрированы"]
    files = [p for st in S.LADDER if st.kind not in ("base", "exact") for w in ("dev", "full") for p in [S.series_path(st, w)] if p.exists()]
    t0 = min(r["time"] for r in rows_reg)
    if any(datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") < t0 for p in files):
        bad.append("ряд записан раньше регистрации")
    if any(r["code_sha"] != S.code_sha() and S.code_sha() != after_change() for r in rows_reg):
        bad.append("sha кода не совпадает с зарегистрированным и не назван в CODE_CHANGE.json")
    fe = tab.FileEngine()
    rows = tab.dev_rows(fe)
    picks = crit.walk(rows, tab.full_of(fe))
    man = json.loads((S.RESULT / "MANIFEST.json").read_text())
    ctrls = {k: man["controls"][k] for p in CTRL_ORDER for k in man["controls"] if k.startswith(p)}  # MANIFEST хранит ключи отсортированными; порядок вывода — как в `ctrl.run_all`
    outs = build_outputs(rows, picks, man["sha"], ctrls, man["registry"])
    for f, v in outs.items():
        got = out.read_csv(S.RESULT / f) if f.endswith(".csv") else (S.RESULT / f).read_text()
        want = out.read_csv_text(v) if f.endswith(".csv") else v
        if not (got.equals(want) if f.endswith(".csv") else got == want):
            bad.append(f"{f}: расходится с пересборкой из рядов")
    return bad


def main(argv: list) -> int:
    if argv == ["--register"]:
        print("\n".join(register()))
    elif argv == ["--controls"]:
        c = ctrl.run_all(calc.Engine())
        print("\n".join(f"{k}: {v}" for k, v in c.items()))
        return 1 if ctrl.failed(c) else 0
    elif argv == ["--run"]:
        print(run())
    elif argv == ["--check"]:
        bad = check()
        print("\n".join(bad) if bad else "LEST HJ5: ряды, выходы и регистрация совпадают с пересборкой: ok")
        return 1 if bad else 0
    else:
        print("использование: --register | --controls | --run | --check", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
