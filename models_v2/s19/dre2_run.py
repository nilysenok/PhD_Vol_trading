"""E4b / К8 (`SPEC_E2_E4.md` разд. 3, 6): бегун выпуска DRe. CLI: `--open`, `--issue d`, `--retro FROM TO`, `--check d`, `--check-arx [cut]`.
Статус: DEVELOPMENT (лист E4b). Порядок `issue(d)` — 16 шагов; все проверки (шаг 15) — до любой записи (№ 174); `--check` идёт тем же `issue(d, write=False)` (№ 182 в), сверка снимком (№ 204 г).
Листы E2/E3/E4a подключаются импортом (`load_deps`); пока их нет, полная цепочка отказывает «лист не готов» — звенья E4b проверяются на сохранённых `rck`, `W1-A1` (`top_arx`).
Формат заморозки `FREEZE_r3.json` (пишет координатор, E5) принят так: `{"v": "dre-freeze-r3", "files": {путь: sha256}, "artifacts": {путь: sha256}?, "packages": {имя: версия, "python": ...}, "sha_code": ...?}`; sha замыкания = sha256 строк «sha  путь\\n» по отсортированным путям.
Запуск: python3 -W ignore -m models_v2.s19.dre2_run --check-arx | --issue 2026-11-27 | --retro 2026-11-10 2026-11-27 | --check 2026-11-27 | --open --da "да 21.11.2026 10:00"
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.metadata as im
import json
import platform
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.s19 import dre2_io as IO
from models_v2.s19 import dre2_top as TOP
from models_v2.s19 import dre2_vypusk as VY

ROOT = IO.ROOT
DRE_DIR = ROOT / "docs/otchety/harj_struct/DRE"
H = ROOT / "data/regen/harj_struct"
STEPS = ("1_gates", "2_src", "3_issue_pair", "4_nodes", "5_frame", "6_w5", "7_cm", "8_rck", "9_wa_state", "10_wa1", "11_k_store", "12_w9", "13_wdr_store", "14_dr", "15_checks", "16_write")
STUB, N_ARCH, ARX_CUT, LAST_ARX_MONTH_ROW = 1.0, 2198, pd.Timestamp("2026-11-10"), 2192
PACKAGES = ("numpy", "pandas", "scipy", "torch", "xgboost", "lightgbm")
SAVED = {"rck": "R/rck", "wa1": "W1/A/W1-A1", "w8": "W8/U/W8-U1", "w9": "W9/X/W9-U1n", "dre": "W15/DR/W15-DRe", "drr": "W15/DR/W15-DRr"}


@dataclass(frozen=True)
class RunPaths:
    freeze: Path = DRE_DIR / "FREEZE_r3.json"
    lock: Path = ROOT / "data/dre_fwd/OPENED_DRE_r3.json"
    vypusk: Path = ROOT / "data/dre_fwd/vypusk/dre_fwd.jsonl"
    runlog: Path = ROOT / "data/dre_fwd/vypusk/run_log.jsonl"
    nodes: Path = ROOT / "data/dre_fwd/nodes"
    code_root: Path = ROOT


class Timer:
    def __init__(self):
        self.sec = {}

    @contextlib.contextmanager
    def step(self, name):
        t = time.time()
        try:
            yield
        finally:
            self.sec[name] = round(time.time() - t, 2)


def _sha(p) -> str:
    return IO.sha_file(p)


def closure_sha(files: dict) -> str:
    return hashlib.sha256("".join("%s  %s\n" % (files[k], k) for k in sorted(files)).encode()).hexdigest()


def load_freeze(paths: RunPaths) -> tuple:
    """-> (sha_code, sha FREEZE_r3.json). Отказ: нет файла; любой файл из `files` или артефакт из `artifacts` отсутствует или изменён; модуль `models_v2/s19/*` или `scripts/fwd/otkrytie_raschet.py` вне заморозки (№ 171, 172); версии пакетов ≠ заморозке."""
    if not paths.freeze.exists():
        raise IO.Refusal("нет FREEZE_r3.json — заморозка раунда не записана")
    fr = json.loads(paths.freeze.read_text(encoding="utf-8"))
    files = fr.get("files") or {}
    need = {p.relative_to(paths.code_root).as_posix() for p in (paths.code_root / "models_v2/s19").glob("*.py")} | {"scripts/fwd/otkrytie_raschet.py"}
    if need - set(files):
        raise IO.Refusal("модуль вне заморозки: %s" % sorted(need - set(files)))
    arts = fr.get("artifacts") or {}
    for grp, nm in ((files, "файлы замыкания"), (arts, "артефакты")):       # каждый файл и каждый артефакт заморозки: отсутствие или иной sha — отказ до чтения цен и записи
        bad = [k for k, s in grp.items() if not (paths.code_root / k).is_file() or _sha(paths.code_root / k) != s]
        if bad:
            raise IO.Refusal("%s ≠ заморозке: %s" % (nm, bad[:5]))
    code = closure_sha(files)
    if fr.get("sha_code") not in (None, code):
        raise IO.Refusal("sha замыкания ≠ записанному в FREEZE_r3.json")
    want = fr.get("packages")
    if not want:
        raise IO.Refusal("в FREEZE_r3.json нет версий пакетов")
    have = {"python": platform.python_version(), **{n: im.version(n) for n in PACKAGES if n in want}}
    diff = {n: (want[n], have.get(n)) for n in want if have.get(n) != want[n]}
    if diff:
        raise IO.Refusal("версии пакетов ≠ заморозке: %s" % diff)
    return code, _sha(paths.freeze)


def gates(paths: RunPaths, need_lock: bool = True) -> tuple:
    """Шаг 1: заморозка, версии, замок r3 (его содержимое = текущей заморозке). -> (sha_code, freeze_sha)."""
    code, fsha = load_freeze(paths)
    if need_lock:
        if not paths.lock.exists():
            raise IO.Refusal("замок r3 не стоит — выпуск отказан до чтения цен")
        lk = json.loads(paths.lock.read_text(encoding="utf-8"))
        if (lk.get("sha_code"), lk.get("freeze")) != (code, fsha):
            raise IO.Refusal("замок r3 поставлен при другой заморозке — отказ")
    return code, fsha


def open_lock(da: str, paths: RunPaths = RunPaths(), now=None) -> str:
    """`--open`: отказ без FREEZE_r3 / при чужом sha / без «да» с датой / при существующем замке (№ 30). Цены не читает."""
    if paths.lock.exists():
        raise IO.Refusal("замок уже стоит — повторное открытие запрещено")
    if not re.match(r"^да\b.*\d{2}\.\d{2}\.\d{4}", da or ""):
        raise IO.Refusal("нет строки «да» координатора с датой")
    code, fsha = load_freeze(paths)
    now = now or VY.now_msk()
    return IO.write_once(paths.lock, {"v": "dre2-lock-1", "opened_at": now.isoformat(), "sha_code": code, "freeze": fsha, "da": da})


def load_deps() -> SimpleNamespace:
    try:
        from models_v2.s19 import dre2_cal as CAL
        from models_v2.s19 import dre2_frame as FR
        from models_v2.s19 import dre2_mid as MID
        from models_v2.s19 import dre2_nodes as ND
        from models_v2.s19 import dre2_src as SRC
    except ImportError as e:
        raise IO.Refusal("лист E2/E3/E4a не готов: %s" % e) from None
    return SimpleNamespace(Src2=SRC.Src2, load_pit_r3=CAL.load_pit_r3, issue_pair=CAL.issue_pair, canon_at=CAL.canon_at, cal_at=CAL.cal_at, nodes_at=ND.nodes_at, frame_m=FR.frame_m,
                           w5_at=MID.w5_at, cm_at=MID.cm_at, rck_at=MID.rck_at, wa_state_at=MID.wa_state_at, wa1_at=MID.wa1_at)


def _same_rows(new: pd.DataFrame, old: pd.DataFrame, nm: str) -> str:
    """R-ARX: первые len(old) строк = сохранённым побитно; строки последнего архивного месяца допускают ≤ 1e-12 отн. (месяц продлён — форма матрицы иная). -> 'exact' | 'tol'."""
    a = new.iloc[: len(old)].reset_index(drop=True)
    if list(a.columns) != list(old.columns) or list(a.dtypes) != list(old.dtypes) or len(a) != len(old):
        raise IO.Refusal("%s: схема ≠ сохранённой" % nm)
    kind = "exact"
    for c in old.columns:
        x, y = a[c].to_numpy(), old[c].to_numpy()
        if np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes():
            continue
        lo = LAST_ARX_MONTH_ROW
        ok = x.dtype.kind == "f" and np.ascontiguousarray(x[:lo]).tobytes() == np.ascontiguousarray(y[:lo]).tobytes() and np.allclose(x[lo:], y[lo:], rtol=1e-12, atol=0, equal_nan=True)
        if not ok:
            raise IO.Refusal("%s: колонка %s ≠ сохранённому ряду (строки до %d — побитно, последний месяц — 1e-12)" % (nm, c, LAST_ARX_MONTH_ROW))
        kind = "tol"
    return kind


def top_stage(cut, src, k1_target, rck, wa1, T: Timer = None) -> dict:
    """Шаги 11–14 (звенья E4b): склад K, W8/W9, склад wdr, DRe/DRr; архивные склады — из сохранённых файлов (R-ARX)."""
    from models_v2.s18 import wdr_data as WDD
    from models_v2.s18 import wk_data as WKD
    T = T or Timer()
    with T.step("11_k_store"):
        stk = TOP.k_store_at(cut, src, k1_target, arch=WKD.load(WKD.OUT))
    with T.step("12_w9"):
        w8, w9 = TOP.w9_at(rck, stk, wa1)
    with T.step("13_wdr_store"):
        stw = TOP.wdr_store_at(cut, src, WDD.load(WDD.OUT))
    with T.step("14_dr"):
        dre, drr = (TOP.dr_at(v, rck, w9, stw) for v in TOP.DR_VARS)
    return dict(stk=stk, stw=stw, w8=w8, w9=w9, dre=dre, drr=drr)


def top_arx(cut=ARX_CUT, T: Timer = None) -> dict:
    """`--check-arx`, звенья E4b: на сохранённых `rck`, `W1-A1` склады и ряды равны сохранённым (W8-U1, W9-U1n, DRe, DRr, `wk_store`, `wdr_store`). Только чтение."""
    from models_v2.s18 import wdr_data as WDD
    from models_v2.s18 import wdr_walk as WDW
    from models_v2.s18 import wf_data as WFD
    from models_v2.s18 import wk_data as WKD
    from models_v2.s19.dre2_src import Src2
    T = T or Timer()
    rck, wa1 = pd.read_parquet(WFD.RCK), pd.read_parquet(H / "W1/A/W1-A1.parquet")
    out = top_stage(cut, Src2(), WKD.k1_by_target(), rck, wa1, T)
    if WDD.store_sha(out["stw"]) != WDW.STORE_SHA:
        raise IO.Refusal("склад wdr: sha массивов ≠ STORE_SHA")
    kinds = {k: _same_rows(out[k], pd.read_parquet(H / (SAVED[k] + ".parquet")), k) for k in ("w8", "w9", "dre", "drr")}
    return dict(kinds=kinds, seconds=dict(T.sec))


def chain(cut, deps, T: Timer, paths: RunPaths = RunPaths()) -> dict:
    """Шаги 2–14 на срезе cut (память, без записи)."""
    from models_v2.s18 import wk_data as WKD
    with T.step("2_src"):
        src = deps.Src2()
    with T.step("3_issue_pair"):
        pit = deps.load_pit_r3()
        d0, t_exp = deps.issue_pair(cut, src, pit)
        if pd.Timestamp(d0) != pd.Timestamp(cut):
            raise IO.Refusal("cut %s — не канонический день (последний %s)" % (cut, d0))
    with T.step("4_nodes"):
        nodes = deps.nodes_at(cut, src, pit, nodes_dir=paths.nodes)
    with T.step("5_frame"):
        x, _ = deps.frame_m(nodes, stub=STUB)
    with T.step("6_w5"):
        w5, gap = deps.w5_at(x, pit, deps.canon_at(cut, src))
    with T.step("7_cm"):
        _, feat = deps.cm_at(cut, src, t_exp, STUB)
    with tempfile.TemporaryDirectory() as td:       # временный кадр W5-G для `r_walk.assemble`: вне data/ и вне снимка; удаляется при выходе
        w5_file = Path(td) / "w5g.parquet"
        w5.to_parquet(w5_file)
        with T.step("8_rck"):
            rck, ctx = deps.rck_at(x, gap, feat, w5, w5_file)
        with T.step("9_wa_state"):
            state = deps.wa_state_at(cut, src)
        with T.step("10_wa1"):
            wa1 = deps.wa1_at(ctx, state, rck, w5_file)
    out = top_stage(cut, src, TOP.k1_target_series(nodes.k1), rck, wa1, T)
    return dict(src=src, pit=pit, nodes=nodes, x=x, w5=w5, rck=rck, wa1=wa1, t_exp=pd.Timestamp(t_exp), **out)


def checks(cut, o: dict) -> str:
    """Шаг 15: пара строки выпуска, длины, конечность F; первые 2198 строк всех рядов = сохранённым (R-ARX). -> 'ok' | 'ok (1e-12 в 2026-11)'."""
    n = len(o["x"])
    for k in ("rck", "wa1", "w8", "w9", "dre", "drr"):
        df = o[k]
        if len(df) != n or pd.Timestamp(df["d"].iloc[-1]) != pd.Timestamp(cut) or pd.Timestamp(df["t_plus"].iloc[-1]) != o["t_exp"]:
            raise IO.Refusal("%s: длина или пара последней строки ≠ (d, t⁺_ожид)" % k)
        if not (np.isfinite(df["F"].iloc[-1]) and df["F"].iloc[-1] > 0):
            raise IO.Refusal("%s: F строки выпуска не конечен или ≤ 0 (подстановок нет, Д4)" % k)
    kinds = {k: _same_rows(o[k], pd.read_parquet(H / (SAVED[k] + ".parquet")), k) for k in SAVED}
    return "ok" if set(kinds.values()) == {"exact"} else "ok (1e-12 в 2026-11)"


def arx_of(paths: RunPaths, code: str) -> str:
    """Итог `--check-arx` того же sha_code из run_log; нет строки — отказ (выпуск без сверки на архиве запрещён)."""
    rows = [r for r in VY.read_rows(paths.runlog) if r.get("mode") == "check-arx" and r.get("sha_code") == code and r.get("status") == "ok"]
    if not rows:
        raise IO.Refusal("нет строки check-arx (ok) для sha_code %s… в run_log" % code[:12])
    return "ok"


def inputs_of(o: dict, d, paths: RunPaths) -> dict:
    """Файлы входов дня d: источник (архив, r2, fwd2 `_main` ≤ d, по манифесту), календарь r3, `nodes/*` до записи строки d."""
    files = dict(o["src"].files_used(d))
    cal, pit = DRE_DIR / "W5_CALENDAR_PIT_r3.csv", o.get("pit")
    if cal.exists() and pit is not None:      # календарь дописывается: хэш только строк, известных к d 18:40 (announced_at), порядок и числа — как в разобранной таблице; дозапись не меняет sha строки d
        known = pit[pd.to_datetime(pit["announced_at"]) <= pd.Timestamp(d).normalize() + pd.Timedelta(hours=18, minutes=40)]
        files["%s[announced<=d18:40]" % IO.rel(cal)] = hashlib.sha256(known.to_csv(index=False).encode("utf-8")).hexdigest()
    for nm, key in (("k23", "date"), ("cfg8", "d")):      # sha содержимого строк ДО дня d: запись строки d файл меняет, повтор и `--check` обязаны давать тот же sha
        f = paths.nodes / (nm + ".parquet")
        raw = b""
        if f.exists():
            df = pd.read_parquet(f)
            raw = pd.util.hash_pandas_object(df[pd.to_datetime(df[key]) < pd.Timestamp(d)], index=False).values.tobytes()
        files["%s[%s<d]" % (IO.rel(f), key)] = hashlib.sha256(raw).hexdigest()
    return files


def record_of(d, o: dict, now, code, fsha, arx, force_retro, paths: RunPaths, started=None) -> dict:
    """`now` — фиксированный момент (тесты) или None: тогда `issued_at` берётся по часам здесь, после всех проверок и расчётов, непосредственно перед сборкой строки."""
    x = o["x"]
    F = {k: float(x[k].iloc[-1]) for k in ("K1", "K2", "K3", "M")}
    F.update(DRe=VY.last_row(o["dre"], "F"), DRr=VY.last_row(o["drr"], "F"), W9=VY.last_row(o["w9"], "F"), cfg8=VY.last_row(o["rck"], "cfg8"), X1=VY.last_row(x, "F"),
             W5G=VY.last_row(o["w5"], "F"), SRCK=VY.last_row(o["rck"], "F"), FA=VY.last_row(o["wa1"], "F"))
    d0 = pd.Timestamp(d)
    month = pd.DatetimeIndex(x["d"])
    refit = dict(cfg8=str(month[(month.year == d0.year) & (month.month == d0.month)][0].date()), W5G=VY.refit_of(o["w5"]), SRCK=VY.refit_of(o["rck"]),
                 W1A=str(pd.Timestamp(o["wa1"]["refit_R"].iloc[-1]).date()), W8=VY.refit_of(o["w8"]), W9=VY.refit_of(o["w9"]), DRe=VY.refit_of(o["dre"]), DRr=VY.refit_of(o["drr"]))
    years = dict(hp_k23=o["t_exp"].year, enc_cfg8=pd.Timestamp(refit["cfg8"]).year, theta_wa=pd.Timestamp(refit["W1A"]).year)
    mk = lambda df, c: df[c].iloc[-1]  # noqa: E731
    w = {"DRe": o["dre"], "DRr": o["drr"], "W9": o["w9"]}
    win, shas = VY.window_info(o["src"], d0), inputs_of(o, d0, paths)
    return VY.build_record(d0, o["t_exp"], False, now or VY.now_msk(), F, {k: mk(v, "lnA") for k, v in w.items()}, {k: mk(v, "active") for k, v in w.items()}, {k: mk(v, "masked") for k, v in w.items()},
                           win, refit, years, code, fsha, shas, arx, freeze_ok=not force_retro, cal=o.get("pit"), started_at=started)


def issue(d, write: bool = True, paths: RunPaths = RunPaths(), deps=None, now=None, force_retro: bool = False) -> dict:
    """Один выпуск (16 шагов, разд. К8). write=False — тот же путь без единой записи (`--check`). Сбой звена после шага 1 → строка `нет выпуска` (если write) и повторный подъём отказа."""
    T, started, cut = Timer(), now or VY.now_msk(), pd.Timestamp(d).normalize()
    with T.step("1_gates"):
        code, fsha = gates(paths)
        arx = arx_of(paths, code)
        deps = deps or load_deps()
    try:
        o = chain(cut, deps, T, paths)
        with T.step("15_checks"):
            arx_now = checks(cut, o)
            rec = record_of(cut, o, now, code, fsha, arx, force_retro, paths, started)
    except (Exception, SystemExit) as e:
        if write:
            VY.write_record(VY.refusal_record(cut, "%s: %s" % (type(e).__name__, e), now or VY.now_msk(), code, fsha, started_at=started), paths.vypusk)
        raise
    if write:
        with T.step("16_write"):
            for nm, key in (("k23", "date"), ("cfg8", "d")):
                row = getattr(o["nodes"], nm).tail(1).drop(columns=["rv"], errors="ignore")
                IO.append_rows(paths.nodes / (nm + ".parquet"), row, key=key)
            VY.write_record(rec, paths.vypusk)
        VY.append_runlog({"v": VY.RUNLOG_VERSION, "mode": "retro" if force_retro else "issue", "d": rec["d"], "start": started.isoformat(), "end": VY.now_msk().isoformat(),
                          "seconds": {s: T.sec.get(s) for s in STEPS}, "sha_code": code, "status": rec["status"], "arx_now": arx_now}, paths.runlog)
    return rec


def check(d, paths: RunPaths = RunPaths(), deps=None, watch=None) -> list:
    """`--check d`: тот же `issue(d, write=False)`; сверка с записанной строкой (без полей времени); снимок `data/dre_fwd`, `data/fwd2`, DRE/ (и каталогов paths) до и после равен."""
    watch = watch or [ROOT / "data/dre_fwd", ROOT / "data/fwd2", DRE_DIR, paths.vypusk.parent, paths.nodes]
    before = IO.snapshot(watch)
    rec = issue(d, write=False, paths=paths, deps=deps)
    rows = [r for r in VY.read_rows(paths.vypusk) if r["d"] == rec["d"] and r["status"] != VY.ST_N]
    bad = [] if rows and all(VY.core(r) == VY.core(rec) for r in rows) else ["строка d=%s не совпала с записанной или не записана" % rec["d"]]
    return bad + IO.diff_snapshots(before, IO.snapshot(watch))


def check_arx(paths: RunPaths = RunPaths(), runlog=None, deps=None) -> int:
    """`--check-arx`: звенья E4b на сохранённых rck, W1-A1 (всегда) + полная цепочка E2–E4a (если листы готовы). Журнал времени пишется при заморозке (боевой) или в `runlog`."""
    T, res, code = Timer(), {}, None
    with T.step("1_gates"), contextlib.suppress(IO.Refusal):
        code = load_freeze(paths)[0]
    kinds = top_arx(ARX_CUT, T)["kinds"]
    print("check-arx E4b: %s; секунды по звеньям: %s" % (kinds, T.sec))
    try:
        deps = deps or load_deps()
        o = chain(ARX_CUT, deps, T, paths)
        with T.step("15_checks"):
            res["full"] = checks(ARX_CUT, o)
        print("check-arx полная цепочка: %s" % res["full"])
    except IO.Refusal as e:
        res["full"] = "не выполнена: %s" % e
        print("check-arx полная цепочка пропущена — %s" % e)
    log = runlog or (paths.runlog if code else None)
    ok = all(v in ("exact", "tol") for v in kinds.values())
    if log:
        VY.append_runlog({"v": VY.RUNLOG_VERSION, "mode": "check-arx", "d": str(ARX_CUT.date()), "start": None, "end": VY.now_msk().isoformat(), "seconds": {s: T.sec.get(s) for s in STEPS},
                          "sha_code": code, "status": "ok" if ok and str(res["full"]).startswith("ok") else "частично", "kinds": kinds}, log)
    print("ok" if ok else "FAIL")
    return 0 if ok else 1


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="dre2_run", description=__doc__.splitlines()[0])
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--da")
    ap.add_argument("--issue")
    ap.add_argument("--retro", nargs=2, metavar=("FROM", "TO"))
    ap.add_argument("--check")
    ap.add_argument("--check-arx", action="store_true")
    ap.add_argument("--runlog")
    a = ap.parse_args(argv)
    if a.open:
        print("замок:", open_lock(a.da))
    elif a.issue:
        print(json.dumps(issue(a.issue), ensure_ascii=False)[:400])
    elif a.retro:
        deps = load_deps()
        src = deps.Src2()
        cal = deps.cal_at(pd.Timestamp(a.retro[1]), src)
        for d in [x for x in pd.DatetimeIndex(cal["date"]) if pd.Timestamp(a.retro[0]) <= x <= pd.Timestamp(a.retro[1])]:
            print(d.date(), issue(d, deps=deps, force_retro=True)["status"])
    elif a.check:
        bad = check(a.check)
        print("ok" if not bad else "ОТКАЗ: " + "; ".join(bad))
        return 1 if bad else 0
    elif a.check_arx:
        return check_arx(runlog=Path(a.runlog) if a.runlog else None)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
