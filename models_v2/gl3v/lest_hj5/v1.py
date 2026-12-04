"""LEST HJ5, Ж-348: критерий В1-Ж348 (отступление от В2 после просмотра результатов; карточка — раздел «Критерий по Ж-348»). `--run` (контроль, досчёт full снизу вверх по допущенным до первой прошедшей
ворота, регистрация каждой ступени ДО её счёта, таблица владельцу), `--check` (только чтение: пересборка выходов из рядов). Неизвестный флаг — отказ без записи (класс № 212 в).
Правило: ступени в порядке карточки; допущена — есть d, w, m, J и переоценка не реже раза в два года (k ≤ 2, не меньше двух переоценок на full); выбрана первая с М17 full ≤ 0,97 × цель.
Пороги устойчивости ступень не отсекают (печатаются справочно). Full — только ворота: ступени между собой по full не сравниваются, выше выбранной full не считается."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.upr11 import harj as H11, spec as S11

from . import calc, ctrl, out, run as R, spec as S, tab, v1tab as T

MAX_K, MIN_REEST_FULL = 2, 2
CYCLE = "LEST-HJ5-V1"
OUTPUTS = ("TABLICA_VLADELTSU.csv", "OBHOD.csv", "USTOICHIVOST.csv", "REZULTAT_V1.md", "MANIFEST_V1.json")
ROLES = ((None, "выбрана по В1-Ж348"), ("S1", "нынешняя простая R14 (UPR11.HJ5.S1)"), ("P5", "выбор по В2 — не принята, Ж-348"), ("E1", "точная T1c10.E1"))
NOTES = ["критерий выбора HAR-J h5 сменён с В2 на В1 по слову владельца (Ж-348 п. 2) ПОСЛЕ просмотра результатов лестницы — отступление от предрегистрации (`otbor_statistika.md` п. 7); выходы В2 (`rezultat/*.csv`) не менялись",
         "окно full — «по дате прогноза» (Ж-348 п. 1): 85 пар последних дат 2025 имеют цель в январе 2026; новых чтений 2026 нет, таблицы не пересчитывались",
         "full нижних допущенных ступеней досчитан этим же движком; пара (id, h) в реестре не повторяется, поэтому для full зарегистрирован отдельный id `LEST.V1.HJ5.<имя>.full` (N растёт на число досчитанных ступеней — верхняя оценка, модель та же)",
         "full у S1 — ряд UPR11 (R14); контроль К2 пересчитал S1 этим движком и сверил с ним до 1e-9. Full у P5, P3 — ряды прежнего расчёта В2; E1 — ссылка",
         "число оценок = параметров × число переоценок (якорей) в окне (карточка §2.1 п. 3); в параметры входит параметр КЛ1 (множитель по закрытым парам)",
         "кризис 2022-02-01…2022-04-30 — окно добавлено дирижёром по слову «кризисам», только на full; в решение не входит"]


def outdir():
    return S.RESULT / "V1"


def eligible(cfg) -> bool:
    """Допуск В1-Ж348: d, w, m, J в модели и переоценка не реже раза в два года (k ≤ 2); ступень с одной оценкой на старте не допускается."""
    return bool(S.admitted(cfg) and cfg.k <= MAX_K and len(H11.anchors_in(cfg.k, S.FULL_YEARS)) >= MIN_REEST_FULL)


def full_id(st: S.Step) -> str:
    return f"LEST.V1.HJ5.{st.name}.full"


def order(rows: list) -> list:
    return rows  # порядок ключа карточки §2.3; не по М17


def usable(r: dict) -> bool:
    return bool(r["eligible"])  # пороги устойчивости В2 ступень не отсекают


def gate_value(r: dict):
    return r["m17_full"]  # ворота — М17 full, не dev


def passes_gate(v) -> bool:
    return v is not None and v <= S.GATE


def choose(rows: list, full_of) -> str | None:
    """Первая в порядке допущенная ступень, прошедшая ворота; full считается лениво и только до неё включительно."""
    for r in order(rows):
        if not usable(r):
            continue
        r["m17_full"] = full_of(r)
        if passes_gate(gate_value(r)):
            return r["name"]
    return None


def above_problems(rows: list, chosen: str | None, regs: set, prior: set, files: set) -> list:
    """Ступени выше выбранной (допущенные): регистрации full и нового ряда full быть не должно; прежние ряды (`prior`) допустимы."""
    if chosen is None:
        return []
    n0 = next(r["n"] for r in rows if r["name"] == chosen)
    return [f"{r['name']}: full у ступени выше выбранной" for r in rows if r["n"] > n0 and r["eligible"] and r["name"] not in prior and (r["name"] in regs or r["name"] in files)]


def reg_row(st: S.Step):
    return next((r for r in reestr.read(R.registry()) if r["kind"] == "reg" and r["id"] == full_id(st) and r.get("h") == str(S.H)), None)


def register_full(st: S.Step) -> None:
    sha = R.sha_all()
    params = reg.sha_obj({"id": st.rid, "kind": st.kind, "kl": st.kl, "cfg": asdict(S.cfg_of(st.raw)), "window": "full", "rule": "В1-Ж348"})
    reestr.register(full_id(st), S.TEAM, CYCLE, "full", sha["code"], params, f"LEST HJ5 V1-Ж348 full {st.name}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}", path=R.registry(), h=S.H)


def need_reg(st: S.Step) -> dict:
    row, sha = reg_row(st), R.sha_all()
    if row is None:
        raise SystemExit(f"{st.name}: full не зарегистрирован до счёта — расчёт отказан")
    if row["code_sha"] != sha["code"]:
        raise SystemExit(f"{st.name}: sha кода изменился после регистрации — расчёт остановлен (доложить)")
    if f"карточка {sha['card'][:16]}" not in row["note"]:
        raise SystemExit(f"{st.name}: карточка изменена после регистрации — расчёт остановлен (доложить)")
    return row


def compute_full(eng: calc.Engine, st: S.Step) -> float:
    """Full ступени (после регистрации): кадр движка → ряд (не перезаписывается) → результат в реестр; М17 full — ворота."""
    need_reg(st)
    p = S.series_path(st, "full")
    if p.exists():
        raise SystemExit(f"{st.name}: ряд full уже записан (не перезаписывается)")
    fr = calc.guard_dates(eng.final(st, "full"))
    fr.to_parquet(p, index=False)
    p.with_suffix(".json").write_text(json.dumps({"id": st.rid, "name": st.name, "stage": "full", "kl": eng.pick(st), "cfg": asdict(S.cfg_of(st.raw)), "code_sha": S.code_sha(), "registered_id": full_id(st), "rule": "В1-Ж348", "n_rows": len(fr)}, indent=1, sort_keys=True))
    m = tab.m17_win(fr, "full")
    reestr.record(full_id(st), m, R.registry(), h=S.H)
    return m


def full_frame(st: S.Step):
    p = S.series_path(st, "full")
    if p.exists():
        return calc.read_series(p)
    return calc.read_series(S11.series_path(S.CELL, "S1", "full")) if st.name == "S1" else None


def make_full_of(eng: calc.Engine, compute: bool):
    def fn(r: dict):
        st = S.BY_NAME[r["name"]]
        fr = full_frame(st)
        if fr is not None:
            return tab.m17_win(fr, "full")
        if not compute:
            raise SystemExit(f"{st.name}: нет ряда full (проверка ничего не считает)")
        register_full(st)
        return compute_full(eng, st)
    return fn


def prepare_rows(fe: tab.FileEngine) -> list:
    rows = tab.dev_rows(fe)
    for r in rows:
        r["eligible"] = eligible(S.cfg_of(S.BY_NAME[r["name"]].raw))
    return rows


def controls(eng: calc.Engine) -> dict:
    c = {"К1 метрика на готовых рядах": ctrl.metric(eng), "К2 S1 пересчитана": ctrl.reproduce(eng, "S1", "S1", "S1")}
    return {k: ("ok: " if ok else "РАСХОЖДЕНИЕ: ") + t for k, (ok, t) in c.items()}


def frames(st: S.Step, eng: calc.Engine) -> dict:
    if st.kind in ("base", "exact"):
        return {w: eng.final(st, w) for w in ("dev", "full")}
    return {"dev": calc.read_series(S.series_path(st, "dev")), "full": full_frame(st)}


def prior_full() -> set:
    st = out.read_csv(S.RESULT / "STUPENI.csv")
    return set(st.loc[st["full_считался"] == "да", "ступень"])


def build_outputs(rows: list, chosen: str | None, eng: calc.Engine, sha: dict, c: dict, rg: dict) -> dict:
    base, s1, fe, owner, items = frames(S.BY_NAME["E2P6"], eng), frames(S.BY_NAME["S1"], eng), tab.FileEngine(eng), [], []
    for nm, role in ROLES:
        st = S.BY_NAME[nm or chosen] if (nm or chosen) else None
        if st is None:
            continue
        fr = frames(st, eng)
        owner.append(T.owner_row(role, st, fe.pick(st), fr, base, s1))
        for w in ("dev", "full"):
            if fr[w] is not None:
                _, tk, yr = T.loss_by(T.pair_L(fr[w], base[w], w), w)
                items.append((st.rid, w, yr, tk))
    tb = T.table_frame(owner)
    return {"TABLICA_VLADELTSU.csv": tb, "OBHOD.csv": T.obhod_frame(rows, chosen, prior_full()), "USTOICHIVOST.csv": T.ust_frame(items),
            "REZULTAT_V1.md": T.rezultat_text(rows, chosen, tb, sha, c, rg, NOTES), "MANIFEST_V1.json": T.manifest(sha, c, rg, chosen)}


def write_outputs(outs: dict, sha: dict) -> None:
    outdir().mkdir(parents=True, exist_ok=True)
    for f, v in outs.items():
        (outdir() / f).write_text(T.header(sha) + v.to_csv(index=False) if f.endswith(".csv") else v)


def run_v1() -> str | None:
    if any((outdir() / f).exists() for f in OUTPUTS):
        raise SystemExit("выходы V1 уже записаны (не перезаписываются)")
    eng = calc.Engine()
    c = controls(eng)
    if ctrl.failed(c):
        raise SystemExit("контроль воспроизведения не пройден — стоп:\n" + "\n".join(f"{k}: {v}" for k, v in c.items()))
    rg = {"before": R.pairs(), "n_before": reestr.n_program(R.registry())}
    rows = prepare_rows(tab.FileEngine(eng))
    chosen = choose(rows, make_full_of(eng, True))
    rg |= {"after": R.pairs(), "n_after": reestr.n_program(R.registry())}
    sha = R.sha_all()
    write_outputs(build_outputs(rows, chosen, eng, sha, c, rg), sha)
    return chosen


def declared_after() -> str | None:
    p = next((q for q in (S.OUT / "CODE_CHANGE_KOR.json", S.OUT / "CODE_CHANGE_V1.json") if q.exists()), None)  # последнее объявленное изменение sha (Ж-349 — KOR)
    return json.loads(p.read_text())["after"] if p else None


def check() -> list:
    """Только чтение: выбор и выходы совпадают с пересборкой из рядов; регистрация full раньше рядов; sha; выше выбранной full нет."""
    bad, man = [], json.loads((outdir() / "MANIFEST_V1.json").read_text())
    eng = calc.Engine()
    rows = prepare_rows(tab.FileEngine(eng))
    chosen = choose(rows, make_full_of(eng, False))
    if chosen != man["chosen"]:
        bad.append(f"выбор {chosen} расходится с MANIFEST_V1.json ({man['chosen']})")
    regs = {st.name: reg_row(st) for st in S.LADDER if st.kind not in ("base", "exact")}
    prior = prior_full()
    files = {st.name for st in S.LADDER if st.kind not in ("base", "exact") and S.series_path(st, "full").exists()}
    bad += above_problems(rows, chosen, {k for k, v in regs.items() if v}, prior, files)
    for n in files - prior:
        row, p = regs[n], S.series_path(S.BY_NAME[n], "full")
        if row is None:
            bad.append(f"{n}: ряд full без регистрации")
        elif datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") < row["time"]:
            bad.append(f"{n}: ряд full записан раньше регистрации")
        elif row["code_sha"] != S.code_sha() and S.code_sha() != declared_after():
            bad.append(f"{n}: sha кода не совпадает с зарегистрированным и не объявлен")
    outs = build_outputs(rows, chosen, eng, man["sha"], man["controls"], man["registry"])
    for f, v in outs.items():
        got = out.read_csv(outdir() / f) if f.endswith(".csv") else (outdir() / f).read_text()
        want = out.read_csv_text(v) if f.endswith(".csv") else v
        if not (got.equals(want) if f.endswith(".csv") else got == want):
            bad.append(f"{f}: расходится с пересборкой из рядов")
    return bad


def main(argv: list) -> int:
    if argv == ["--run"]:
        print(run_v1())
    elif argv == ["--check"]:
        bad = check()
        print("\n".join(bad) if bad else "LEST HJ5 V1: выбор, ряды, регистрация и выходы совпадают с пересборкой: ok")
        return 1 if bad else 0
    else:
        print("использование: --run | --check", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
