"""Пункт 8: мутанты на код T12_17o (st12_har, st12_cell, общий cell) против тестов автора (tests/test_gl3v_xgbtik_st12_*).
Для каждого мутанта: копия models_v2 + тестов во временном каталоге, ОДНА замена, запуск pytest (тесты автора не менялись, репозиторий не меняется).
Запуск: OMP_NUM_THREADS=1 python3 mut17.py <каталог-копий> [--all-tests] [--no-base] [имена]   (--all-tests: все test_gl3v_xgbtik_*, для выживших)
Снимок матрицы подключается ссылкой (читается тестами *_real; строк после 31.12.2025 в снимке нет — p0_snimok.py)."""
import os, shutil, subprocess, sys, time
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
args = [a for a in sys.argv[1:]]
W = Path(args.pop(0))
ALL = "--all-tests" in args
ONLY = {a for a in args if not a.startswith("--")}
HAR, CELL12, CORE = "st12_har.py", "st12_cell.py", "cell.py"
V0OLD = '"v0": np.where(np.isfinite(v0), v0, 0.0)}, index=p.index)'
MUT = [
    ("M1_v0_iz_dnya_t_plus_1", HAR, V0OLD,
     '"v0": pd.Series(np.where(np.isfinite(v0), v0, 0.0), index=p.index).groupby(p["ticker"], sort=False).shift(-1).fillna(0.0).to_numpy()}, index=p.index)',
     "v0 = значение ДНЯ t+1 (сдвиг готового ряда v0 вперёд внутри бумаги)"),
    ("M2a_srednee_obema_po_vsem_bumagam", HAR, 'vm = g["volume"].transform(lambda s: s.rolling(VOL_DAYS, min_periods=1).mean()).to_numpy(dtype=float)',
     'vm = p["volume"].rolling(VOL_DAYS, min_periods=1).mean().to_numpy(dtype=float)',
     "среднее объёма — скользящее окно по строкам ВСЕХ бумаг подряд (а не своей бумаги)"),
    ("M2b_srednee_obema_po_bumagam_za_den", HAR, 'vm = g["volume"].transform(lambda s: s.rolling(VOL_DAYS, min_periods=1).mean()).to_numpy(dtype=float)',
     'vm = p.groupby("date")["volume"].transform("mean").to_numpy(dtype=float)', "среднее объёма — по всем бумагам за тот же день (поперечное)"),
    ("M3_opora_s_prognoznym_godom", CELL12, 'bfin=_base(df, y, fin, sp["var"])', 'bfin=_base(df, y, np.ones(len(df), dtype=bool), sp["var"])',
     "опора итога оценена на ВСЕХ строках бумаги (включая прогнозный год и позже)"),
    ("M4_s2_ddof0", CORE, "np.var((y - yhat)[ok], ddof=1)", "np.var((y - yhat)[ok], ddof=0)", "s² с ddof = 0 (Д7: 1)"),
    ("M5_znak_v0", HAR, "np.log(np.where(okv, vol, 1.0)) - np.log(np.where(okv, vm, 1.0))", "np.log(np.where(okv, vm, 1.0)) - np.log(np.where(okv, vol, 1.0))",
     "дополнительный: перепутан знак v0 (ln среднего − ln объёма)"),
    ("M7_s2_obuch_ddof0_tolko_v_itoge", "st7_cell.py", "s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))",
     "s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n))) * (1 - 1.0 / max(1, int((rv[fin] > 0).sum())))",
     "дополнительный: ddof = 0 только в s²-обуч итоговой модели (она входит в T2p); s²-вал не тронут"),
    ("M6_okno_obema_21", HAR, "VOL_DAYS = 22", "VOL_DAYS = 21", "дополнительный: окно среднего объёма 21 день вместо 22"),
]


def skeleton(dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(R / "models_v2", dst / "models_v2", ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "tests").mkdir()
    for f in (R / "tests").glob("test_gl3v_xgbtik_*.py"):
        shutil.copy(f, dst / "tests" / f.name)
    cfg = dst / "moex_volatility/data/prepared"
    cfg.mkdir(parents=True)
    shutil.copy(R / "moex_volatility/data/prepared/config.json", cfg / "config.json")
    t = dst / "docs/plany/xgb/tik"
    t.mkdir(parents=True)
    xd = dst / "data/regen/gl3v/XGBTIK"
    (xd / "cells/T1").mkdir(parents=True)
    for f in (R / "data/regen/gl3v/XGBTIK/cells/T1").iterdir():
        if f.stem.rsplit("_", 1)[-1] in {"2017", "2018", "2019", "2020", "2021"}:
            shutil.copy(f, xd / "cells/T1" / f.name)
    (xd / "matrica_234.parquet").symlink_to(R / "data/regen/gl3v/XGBTIK/matrica_234.parquet")
    for n in ("SETKA.csv", "SETKA_T5.csv", "VHODY_SHA.csv"):
        if (R / "docs/plany/xgb/tik" / n).exists():
            shutil.copy(R / "docs/plany/xgb/tik" / n, t / n)


def run(dst: Path):
    t0 = time.time()
    sel = ["tests"] if ALL else sorted(str(p.relative_to(dst)) for p in (dst / "tests").glob("test_gl3v_xgbtik_st12_*.py"))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *([] if "--no-x" in sys.argv else ["-x"]), "--no-header", *sel], cwd=dst, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(dst / "tests") + ":" + str(dst)})
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in tail if l.startswith("FAILED")]
    summ = [l for l in tail if (" passed" in l or " failed" in l or " skipped" in l) and " in " in l]
    return p.returncode, (failed[0][:200] + " | всего упало: " + str(len(failed)) + " | " + (summ[-1][:80] if summ else "") if failed else summ[-1][:170] if summ else tail[-1][:170] if tail else p.stderr[-170:]), round(time.time() - t0)


if __name__ == "__main__":
    if "--no-base" not in sys.argv:
        base = W / "base"
        skeleton(base)
        print("БАЗА (без мутации):", run(base), flush=True)
        shutil.rmtree(base)
    for name, f, old, new, desc in MUT:
        if ONLY and name not in ONLY:
            continue
        d = W / name
        skeleton(d)
        pf = d / "models_v2/gl3v/xgbtik" / f
        s = pf.read_text()
        if old not in s:
            print(name, "МУТАЦИЯ НЕ ПРИМЕНИЛАСЬ", flush=True)
            shutil.rmtree(d)
            continue
        pf.write_text(s.replace(old, new, 1))
        rc, msg, sec = run(d)
        print(f"{name}\t{'ПОЙМАН' if rc != 0 else 'НЕ ПОЙМАН'}\t{sec}с\t{desc}\t{msg}", flush=True)
        shutil.rmtree(d)
