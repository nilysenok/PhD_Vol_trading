"""Пункт 7: мутанты на код T12_16s / T12_15 (st10_*, st11_*, общие st7_cell, st6_pick, ocenka, cell) против тестов автора (tests/test_gl3v_xgbtik_st10_*, st11_*).
Для каждого мутанта: копия models_v2 + тестов во временном каталоге, ОДНА замена, запуск pytest (тесты автора не менялись, репозиторий не меняется).
Запуск: OMP_NUM_THREADS=1 python3 mut16.py <каталог-копий> [--all-tests] [--no-base] [имена]   (--all-tests: все test_gl3v_xgbtik_*, для выживших)
Снимок матрицы подключается ссылкой (читается тестами *_real; строк после 31.12.2025 в снимке нет — проверено p0_snimok.py)."""
import os, shutil, subprocess, sys, time
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
args = [a for a in sys.argv[1:]]
W = Path(args.pop(0))
ALL = "--all-tests" in args
ONLY = {a for a in args if not a.startswith("--")}
H11, H10, C11, C10, C7, PK, OC, CORE = "st11_har.py", "st10_har.py", "st11_cell.py", "st10_cell.py", "st7_cell.py", "st6_pick.py", "ocenka.py", "cell.py"
MUT = [
    # --- пять обязательных ---
    ("A1_w0_s_dnem_t_plus_1", H11, '"w0": g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean()),',
     '"w0": g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean().shift(-1)),', "w0 (T12_16s) — среднее дней t-3…t+1 (захват дня t+1)"),
    ("A2_sn0_iz_dnya_t_plus_1", H11, '"sn0": np.where(np.isfinite(sn), sn, SN_FALLBACK),',
     '"sn0": pd.Series(np.where(np.isfinite(sn), sn, SN_FALLBACK), index=p.index).groupby(p["ticker"], sort=False).shift(-1).fillna(SN_FALLBACK).to_numpy(),',
     "sn0 = доля отрицательной полудисперсии ДНЯ t+1 (сдвиг готового ряда)"),
    ("A3_opora_po_vsem_godam", C11, 'bfin=_base(df, y, fin, sp["var"])', 'bfin=_base(df, y, np.ones(len(df), dtype=bool), sp["var"])',
     "опора итога оценена на ВСЕХ строках бумаги (включая прогнозный и более поздние годы)"),
    ("A4_derevya_bez_base_margin_v_prognoze", C7, "yhat = bst.predict(_mk(df, te, cols, bfin), iteration_range=(0, n))",
     "yhat = bst.predict(_dm(df[te], cols), iteration_range=(0, n))", "деревья обучены с base_margin, прогноз года Y — без него (общая функция _final)"),
    ("A5_T2p_s2_na_2", OC, '("T2p", rows["s2_tr"] / 4)', '("T2p", rows["s2_tr"] / 2)', "форма T2p = exp(ŷ + s²/2) вместо s²/4"),
    # --- дополнительные ---
    ("B1_w0_T12_15_s_dnem_t_plus_1", H10, '"w0": g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean()),',
     '"w0": g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean().shift(-1)),', "w0 (T12_15) с днём t+1"),
    ("B2_fallback_po_vsem_strokam", C11, "fitted, fb = fit(df, y, fit_mask, var), float(np.mean(y[fit_mask]))", "fitted, fb = fit(df, y, fit_mask, var), float(np.mean(y))",
     "заглушка опоры (среднее ln RV) — по всем строкам, включая прогнозный год"),
    ("B3_W_DAYS_6", H10, "W_DAYS, M_DAYS = 5, 22", "W_DAYS, M_DAYS = 6, 22", "окно w0 — 6 дней вместо 5 (и у T12_15, и у T12_16s)"),
    ("B4_vybor_s_yakorem_Y_plus_1", C7, "for a in range(2017, year + 1):", "for a in range(2017, year + 2):", "общий выбор берёт кривую якоря Y+1 (общая load_per_year)"),
    ("B5_vybor_mediana_bumag", PK, "means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])",
     "means.append([float(np.median([m[k] for m in maps.values()])) for k in ks])", "общий выбор: медиана по бумагам вместо среднего"),
    ("B6_s2_ddof0", CORE, "np.var((y - yhat)[ok], ddof=1)", "np.var((y - yhat)[ok], ddof=0)", "s² с ddof = 0 (Д7: 1)"),
    ("B7_sn0_polozhitelnaya_dolya", H11, "sn = np.where(ok, neg / np.where(ok, rv, 1.0), SN_FALLBACK)", "sn = np.where(ok, (rv - neg) / np.where(ok, rv, 1.0), SN_FALLBACK)",
     "sn0 — доля НЕотрицательной полудисперсии (перепутан знак)"),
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
    sel = ["tests"] if ALL else sorted(str(p.relative_to(dst)) for pat in ("st11_*", "st10_*") for p in (dst / "tests").glob(f"test_gl3v_xgbtik_{pat}.py"))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "--no-header", *sel], cwd=dst, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(dst / "tests") + ":" + str(dst)})
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in tail if l.startswith("FAILED")]
    summ = [l for l in tail if (" passed" in l or " failed" in l or " skipped" in l) and " in " in l]
    return p.returncode, (failed[0][:170] if failed else summ[-1][:170] if summ else tail[-1][:170] if tail else p.stderr[-170:]), round(time.time() - t0)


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
