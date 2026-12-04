"""LEST HJ5, Ж-349: циклы до коридора (HAR-J h5, М17 full 0,703–0,740, окно full — по дате прогноза). Один цикл — одна ступень лестницы вниз от нынешней простой S1, порядок и ожидания — таблица H5-1…H5-11
плана `docs/plany/lestnicy/CIKLY_KORIDOR.md` (записана до счёта). Отбор — по dev, full — только проверка «в коридоре или нет»; первая ступень в коридоре — стоп, ступени ниже на full не считаются.
`--run` (контроли, full ступеней без ряда: регистрация ДО счёта → счёт движком `calc.Engine` → результат в реестр; каталоги циклов, сводка, ИТОГ), `--check` (только чтение: пересборка из рядов).
Ряды full, посчитанные 03.12 до правила (L2, P1k0, L1, N2 — досчёт V1; N2k0, DW, L0b, DJ, L0a — справочные колонки В2), берутся как есть и не пересчитываются. Новые ряды — `OUT/KOR/`. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.upr11 import harj as H11, spec as S11

from . import calc, ctrl, kor_tab as T, out, run as R, spec as S, tab, v1

CORR_LO, CORR_HI = 0.703, 0.740  # коридор владельца (Ж-349): цель на full достигнута, запас не больше 5 %; границы входят
CYCLE = "LEST-HJ5-KOR"
OUTPUTS = ("CIKLY_HJ5.csv", "ITOG.md", "MANIFEST_KOR.json")
CTRL_ORDER = R.CTRL_ORDER + ("К5 ",)
PLAN = (  # (цикл, ступень, диапазон ожидания М17 full, текст ожидания) — как записано в плане до счёта (04.12, 00:10); у посчитанных 03.12 диапазон — записанное число ± 5e-5
    (1, "P1", (0.63, 0.65), "0,63–0,65 — ниже коридора"), (2, "L3", (0.76, 0.78), "0,76–0,78 — цель не достигнута"),
    (3, "L2", (0.64345, 0.64355), "посчитан 03.12 (В1): 0,6435 — ниже коридора"), (4, "P1k0", (0.77055, 0.77065), "посчитан 03.12 (В1): 0,7706 — цель не достигнута"),
    (5, "L1", (0.76985, 0.76995), "посчитан 03.12 (В1): 0,7699 — цель не достигнута"), (6, "N2", (0.62685, 0.62695), "посчитан 03.12 (В2, справочно): 0,6269 — ниже коридора"),
    (7, "N2k0", (0.76, 0.78), "0,76–0,78 — цель не достигнута"), (8, "DW", (0.74, 0.76), "0,74–0,76 — на верхней границе коридора; исход не предрешён"),
    (9, "L0b", (0.76, 0.79), "0,76–0,79 — цель не достигнута"), (10, "DJ", (0.77, 0.80), "0,77–0,80 — цель не достигнута"), (11, "L0a", (0.79, 0.82), "0,79–0,82 — цель не достигнута"))
NOTES = ["порядок, ожидания и правило остановки записаны в `CIKLY_KORIDOR.md` до счёта (04.12); коридор — слова владельца (Ж-349): HAR-J h5 0,703–0,740, границы входят",
         "full у L2, P1k0, L1 (досчёт V1) и N2 — как посчитано 03.12 до правила коридора; у N2k0, DW, L0b, DJ, L0a ряды full уже были записаны 03.12 23:10 как справочные колонки В1/В3 прежнего расчёта (`rezultat/STUPENI.csv`, «full_считался = да»): "
         "не пересчитаны (движок не перезаписывает ряды), в плане их ожидания записаны без учёта этих чисел — «попало ли» для них сравнение с готовым числом, не прогноз",
         "новые ряды full (ступени без ряда) — `data/regen/gl3v/LEST/HJ5/KOR/`, отдельные id `LEST.KOR.HJ5.<имя>.full` (цикл `LEST-HJ5-KOR`): пара (id, h) прежней регистрации не повторяется; N растёт на число досчитанных ступеней",
         "окно full — «по дате прогноза» (Ж-348 п. 1): 85 пар последних дат 2025 имеют цель в январе 2026; новых чтений 2026 нет",
         "переоценка не реже раза в два года (условие владельца) проверена по коду: `k ≤ 2` и не меньше двух якорей на full; ступень, не отвечающая ему, в коридор не засчитывается",
         "sha пакета изменился добавлением `kor.py`, `kor_tab.py` и правкой функций `run.after_change`, `v1.declared_after` (чтение `CODE_CHANGE_KOR.json`); расчётный путь не менялся"]


def cikly_dir():
    return S.RESULT.parent / "cikly"


def kor_id(st: S.Step) -> str:
    return f"LEST.KOR.HJ5.{st.name}.full"


def kor_path(st: S.Step):
    return S.OUT / "KOR" / f"{st.rid}.full.parquet"


def in_corridor(m) -> bool:
    return m is not None and CORR_LO <= m <= CORR_HI


def position(m) -> str:
    return "в коридоре" if in_corridor(m) else "ниже коридора" if m < CORR_LO else "выше цели (цель не достигнута)"


def reest_ok(cfg) -> bool:
    """Условие владельца: переоценка не реже раза в два года (k ≤ 2, не меньше двух якорей на full); C1/R9-подобная ступень с одной оценкой не допускается."""
    return bool(cfg.k <= v1.MAX_K and len(H11.anchors_in(cfg.k, S.FULL_YEARS)) >= v1.MIN_REEST_FULL)


def gate_value(r: dict):
    return r["m17_full"]  # коридор — по М17 full, не dev


def counts(r: dict) -> bool:
    v = gate_value(r)
    return bool(in_corridor(v) and r["reest_ok"])


def should_stop(r: dict) -> bool:
    return counts(r)


def walk(rows: list, full_of, on_step=None) -> str | None:
    """Ступени по порядку цикла: full лениво (`full_of(r)` → (М17 full, источник)); первая ступень, засчитанная в коридор, — стоп, ниже full не запрашивается. Возвращает имя ступени остановки."""
    stop = None
    for r in rows:
        if stop:
            r |= {"m17_full": None, "source": None, "stopped_by": stop, "stop": False, "in_corr": False, "hit": False, "pos": "", "decision": f"не считался: остановка на {stop}"}
            continue
        r["m17_full"], r["source"] = full_of(r)
        r["in_corr"], r["pos"], r["stop"], r["stopped_by"] = counts(r), position(r["m17_full"]), should_stop(r), None
        lo, hi = r["exp_rng"]
        r["hit"] = lo <= r["m17_full"] <= hi
        r["decision"] = ("СТОП: первая ступень в коридоре" + ("" if r["har"] else "; не HAR (нет " + ",".join(r["missing"]) + ") — решение владельца")) if r["stop"] else \
            "дальше: " + ("в коридоре не засчитана — переоценка реже раза в два года" if in_corridor(r["m17_full"]) and not r["reest_ok"] else r["pos"])
        stop = r["name"] if r["stop"] else None
        if on_step:
            on_step(r)
    return stop


def make_rows() -> list:
    """Строки циклов по порядку плана: состав, сложность, М17 dev из рядов dev; full и всё, что от него зависит, — `walk`."""
    fe, rows = tab.FileEngine(), []
    for n, name, rng, text in PLAN:
        st = S.BY_NAME[name]
        cfg, kl = S.cfg_of(st.raw), fe.pick(st)
        cx, mem = S11.complexity(cfg, kl), S.members(cfg)
        rows.append({"n": n, "name": name, "id": st.rid, "st": st, "har": S.admitted(cfg), "missing": [x for x in ("d", "w", "m", "J") if x not in mem], "params": cx["params"], "est_dev": cx["estimates"],
                     "est_full": cx["params"] * cx["reest_full"], "k": cfg.k, "reest_full": cx["reest_full"], "reest_ok": reest_ok(cfg), "kl": kl,
                     "m17_dev": tab.m17_win(calc.read_series(S.series_path(st, "dev")), "dev"), "m17_full": None, "exp_rng": rng, "exp_text": text})
    return rows


def reg_row(rid: str):
    return next((r for r in reestr.read(R.registry()) if r["kind"] == "reg" and r["id"] == rid and r.get("h") == str(S.H)), None)


def existing(st: S.Step):
    """(путь ряда full, источник) — ряд 03.12 до правила или ряд цикла коридора; None — ряда нет."""
    for p, src in ((S.series_path(st, "full"), "old"), (kor_path(st), "kor")):
        if p.exists():
            return p, src
    return None


def register_full(st: S.Step) -> None:
    sha = R.sha_all()
    params = reg.sha_obj({"id": st.rid, "kind": st.kind, "kl": st.kl, "cfg": asdict(S.cfg_of(st.raw)), "window": "full", "rule": "Ж-349 коридор"})
    reestr.register(kor_id(st), S.TEAM, CYCLE, "full", sha["code"], params, f"LEST HJ5 KOR full {st.name}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}", path=R.registry(), h=S.H)


def need_reg(st: S.Step) -> dict:
    row, sha = reg_row(kor_id(st)), R.sha_all()
    if row is None:
        raise SystemExit(f"{st.name}: full не зарегистрирован до счёта — расчёт отказан")
    if row["code_sha"] != sha["code"]:
        raise SystemExit(f"{st.name}: sha кода изменился после регистрации — расчёт остановлен (доложить)")
    if f"карточка {sha['card'][:16]}" not in row["note"]:
        raise SystemExit(f"{st.name}: карточка изменена после регистрации — расчёт остановлен (доложить)")
    return row


def compute_full(eng, st: S.Step) -> float:
    """Full ступени (после регистрации): кадр движка → ряд (не перезаписывается) → результат в реестр; М17 full — для проверки коридора."""
    need_reg(st)
    p = kor_path(st)
    if p.exists():
        raise SystemExit(f"{st.name}: ряд full уже записан (не перезаписывается)")
    fr = calc.guard_dates(eng.final(st, "full"))
    p.parent.mkdir(parents=True, exist_ok=True)
    fr.to_parquet(p, index=False)
    p.with_suffix(".json").write_text(json.dumps({"id": st.rid, "name": st.name, "stage": "full", "kl": eng.pick(st), "cfg": asdict(S.cfg_of(st.raw)), "code_sha": S.code_sha(), "registered_id": kor_id(st), "rule": "Ж-349 коридор", "n_rows": len(fr)}, indent=1, sort_keys=True))
    m = tab.m17_win(fr, "full")
    reestr.record(kor_id(st), m, R.registry(), h=S.H)
    return m


def make_full_of(eng, compute: bool):
    def fn(r: dict):
        st, ex = r["st"], existing(r["st"])
        if ex:
            return tab.m17_win(calc.read_series(ex[0]), "full"), ex[1]
        if not compute:
            raise SystemExit(f"{st.name}: нет ряда full (проверка ничего не считает)")
        if reg_row(kor_id(st)) is None:
            register_full(st)
        return compute_full(eng, st), "kor"
    return fn


def fill_info(r: dict) -> None:
    """Реестр, по которому ряд зарегистрирован до счёта, время регистрации и время записи ряда."""
    st, p = r["st"], existing(r["st"])[0]
    v1id = f"LEST.V1.HJ5.{st.name}.full"
    rid = kor_id(st) if r["source"] == "kor" else v1id if reg_row(v1id) else st.rid
    row = reg_row(rid)
    r |= {"reg_id": rid, "reg_time": row["time"] if row else "", "ser_time": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")}


def write_text(p, text: str) -> None:
    if p.exists() and p.read_text() != text:
        raise SystemExit(f"{p}: уже записан иначе (не перезаписывается)")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def cycle_files(r: dict, sha: dict) -> dict:
    d = cikly_dir() / f"C{r['n']:02d}_{r['name']}"
    return {d / "SHAG.csv": T.header(sha) + T.shag_row_frame(r, CORR_LO, CORR_HI).to_csv(index=False), d / "SHAG.md": T.shag_md(r, CORR_LO, CORR_HI)}


def saved_control() -> tuple:
    """Контроль воспроизведения из сохранённых рядов: М17 S1 и L2 равны записанным (решения листа, FIX R14, реестр) до 1e-9."""
    d11 = ctrl._dec("11")
    s1 = next(s for s in d11["steps"] if s["id"] == "UPR11.HJ5.S1")["m17_dev"]
    res = {r["id"]: float(r["qlike_dev"]) for r in reestr.read(R.registry()) if r["kind"] == "res" and r["qlike_dev"] and r.get("h") == str(S.H)}
    pairs = [("S1 dev", tab.m17_win(calc.read_series(S.series_path(S.BY_NAME["S1"], "dev")), "dev"), s1),
             ("S1 full", tab.m17_win(calc.read_series(S11.series_path(S.CELL, "S1", "full")), "full"), ctrl._fix_raw()["UPR11.HJ5.S1"]),
             ("L2 dev", tab.m17_win(calc.read_series(S.series_path(S.BY_NAME["L2"], "dev")), "dev"), res["UPR12.HJ5.L2"]),
             ("L2 full", tab.m17_win(calc.read_series(S.series_path(S.BY_NAME["L2"], "full")), "full"), res["LEST.V1.HJ5.L2.full"])]
    err = max(abs(a - b) for _, a, b in pairs)
    return err <= 1e-9, "; ".join(f"{k} {a:.9f} против записанного {b:.9f}" for k, a, b in pairs) + f"; макс. расхождение {err:.2e} (допуск 1e-9)"


def controls(eng) -> dict:
    c = ctrl.run_all(eng)
    ok, t = saved_control()
    return c | {"К5 S1 и L2 из сохранённых рядов = записанным": ("ok: " if ok else "РАСХОЖДЕНИЕ: ") + t}


def summary(rows: list, sha: dict, c: dict, rg: dict) -> dict:
    s1 = tab.m17_win(calc.read_series(S11.series_path(S.CELL, "S1", "full")), "full")
    return {"CIKLY_HJ5.csv": T.header(sha) + T.cikly_frame(rows, CORR_LO, CORR_HI).to_csv(index=False), "ITOG.md": T.itog_text(rows, s1, CORR_LO, CORR_HI, sha, c, rg, NOTES),
            "MANIFEST_KOR.json": T.manifest(sha, c, rg, rows, CORR_LO, CORR_HI)}


def run_kor() -> str | None:
    if any((cikly_dir() / f).exists() for f in OUTPUTS):
        raise SystemExit("выходы циклов уже записаны (не перезаписываются)")
    eng = calc.Engine()
    c = controls(eng)
    if ctrl.failed(c):
        raise SystemExit("контроль воспроизведения не пройден — стоп:\n" + "\n".join(f"{k}: {v}" for k, v in c.items()))
    rg, sha, rows = {"before": R.pairs(), "n_before": reestr.n_program(R.registry())}, R.sha_all(), make_rows()

    def step(r: dict) -> None:
        fill_info(r)
        for p, text in cycle_files(r, sha).items():
            write_text(p, text)
    stop = walk(rows, make_full_of(eng, True), step)
    rg |= {"after": R.pairs(), "n_after": reestr.n_program(R.registry())}
    for f, text in summary(rows, sha, c, rg).items():
        write_text(cikly_dir() / f, text)
    return stop


def check_cycle(r: dict, sha: dict) -> list:
    """Один цикл: регистрация full раньше ряда, sha кода (для рядов цикла коридора), каталог цикла равен пересборке (время записи ряда берётся записанное и сверяется только «не раньше регистрации»)."""
    fill_info(r)
    d, bad, row = cikly_dir() / f"C{r['n']:02d}_{r['name']}", [], reg_row(r["reg_id"])
    if row is None or r["ser_time"] < row["time"]:
        bad.append(f"{r['name']}: ряд записан раньше регистрации или регистрации нет")
    elif r["source"] == "kor" and row["code_sha"] != S.code_sha() and S.code_sha() != v1.declared_after():
        bad.append(f"{r['name']}: sha кода не совпадает с зарегистрированным и не объявлен")
    if not (d / "SHAG.csv").exists() or not (d / "SHAG.md").exists():
        return bad + [f"{d.name}: каталог цикла не записан"]
    got = out.read_csv(d / "SHAG.csv")
    r["ser_time"] = got["время_ряда"].iloc[0]
    if not got.equals(out.read_csv_text(T.shag_row_frame(r, CORR_LO, CORR_HI))):
        bad.append(f"{d.name}/SHAG.csv: расходится с пересборкой из рядов")
    if (d / "SHAG.md").read_text() != T.shag_md(r, CORR_LO, CORR_HI):
        bad.append(f"{d.name}/SHAG.md: расходится с пересборкой из рядов")
    return bad


def check() -> list:
    """Только чтение: пересборка циклов и сводки из рядов; регистрация full раньше рядов; sha кода; ниже остановки новых рядов цикла коридора нет."""
    man = json.loads((cikly_dir() / "MANIFEST_KOR.json").read_text())
    rows = make_rows()
    stop = walk(rows, make_full_of(calc.Engine(), False))
    bad = [] if stop == man["stopped_at"] else [f"остановка {stop} расходится с MANIFEST_KOR.json ({man['stopped_at']})"]
    for r in rows:
        if r["m17_full"] is None:
            bad += [f"{r['name']}: ряд цикла коридора ниже остановки"] if kor_path(r["st"]).exists() else []
        else:
            bad += check_cycle(r, man["sha"])
    ctrls = {k: man["controls"][k] for p in CTRL_ORDER for k in man["controls"] if k.startswith(p)}  # MANIFEST хранит ключи отсортированными; порядок вывода — как в `ctrl.run_all` + К5
    for f, text in summary(rows, man["sha"], ctrls, man["registry"]).items():
        p = cikly_dir() / f
        same = out.read_csv(p).equals(out.read_csv_text(T.cikly_frame(rows, CORR_LO, CORR_HI))) if f.endswith(".csv") else p.read_text() == text
        bad += [] if same else [f"{f}: расходится с пересборкой из рядов"]
    return bad


def main(argv: list) -> int:
    if argv == ["--run"]:
        print(run_kor())
    elif argv == ["--check"]:
        bad = check()
        print("\n".join(bad) if bad else "LEST HJ5 KOR: циклы, ряды, регистрация и выходы совпадают с пересборкой: ok")
        return 1 if bad else 0
    else:
        print("использование: --run | --check", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
