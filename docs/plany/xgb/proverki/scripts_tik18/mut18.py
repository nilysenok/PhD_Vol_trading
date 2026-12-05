"""Пункт 8: мутанты на код T12_18gp12 (st14_*, st12_har, st6_pick, st9_forms) против тестов автора (tests/test_gl3v_xgbtik_st14_*).
Для каждого мутанта: копия models_v2 + тестов во временном каталоге, ОДНА замена, запуск pytest (тесты автора не менялись, репозиторий не меняется).
Запуск: OMP_NUM_THREADS=1 python3 mut18.py <каталог-копий> [--all-tests] [--no-base] [--no-x] [имена]   (--all-tests: все test_gl3v_xgbtik_*, для выживших)
Снимок матрицы и gains подключаются ссылками (читаются тестами *_real; только чтение)."""
import os, shutil, subprocess, sys, time
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
args = [a for a in sys.argv[1:]]
W = Path(args.pop(0))
ALL = "--all-tests" in args
ONLY = {a for a in args if not a.startswith("--")}
HAR14, CELL14, STG14, HAR12, PICK, FORMS9, CORE = "st14_har.py", "st14_cell.py", "st14_stages.py", "st12_har.py", "st6_pick.py", "st9_forms.py", "cell.py"
BOUNDS = "    bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[fin])\n"
MUT = [
    ("M1_otbor_po_modelyam_yakorya_Y", STG14, "gain_path(t, h, year - 1, root)", "gain_path(t, h, year, root)", "отбор признаков по total_gain моделей якоря Y (а не Y−1)"),
    ("M2_pol_po_vsem_strokam", HAR14, '    floor = floor_of(d, "p") if var == "gp" else None\n', '    floor = floor_of(df, "p") if var == "gp" else None\n',
     "1-й процентиль d0 по ВСЕМ строкам бумаги (включая валидацию, прогноз и позже), а не по обучающим"),
    ("M3_granitsy_s_prognoznym_godom", CELL14, BOUNDS, "    bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[fin | te])\n", "границы v0 итоговой модели — по обучающим строкам и прогнозному году"),
    ("M3b_granitsy_nastroyki_s_validaciej", CELL14, BOUNDS, "    bd_tr, bd_fin = bounds_of(df[tr | va]), bounds_of(df[fin])\n", "границы v0 модели настройки — с валидационным годом"),
    ("M4_derevya_na_23_vhodah", STG14, "        own = select_features(gains, own, K_SEL)\n", "        own = own\n", "деревья получают все 23 собственных (+ w0, m0) вместо 12 отобранных"),
    ("M4b_K_SEL_13", STG14, "K_SEL = 12  #", "K_SEL = 13  #", "дополнительный: отбор 13 признаков вместо 12 (константа)"),
    ("M5_c_035", FORMS9, '"T2c30": 0.30', '"T2c30": 0.35', "форма T2c30 с c = 0,35 вместо 0,30"),
    ("M6_cel_opory_bez_pola", HAR14, "    if floor is not None:  # пол цели оценки: ln(max(RV, пол) + EPS)\n", "    if False:  # пол цели оценки\n",
     "дополнительный: цель оценки опоры не ограничена полом (регрессоры — да)"),
    ("M7_pol_pct5", HAR12, "FLOOR_PCT = 1.0", "FLOOR_PCT = 5.0", "дополнительный: пол — 5-й процентиль вместо 1-го (константа st12_har)"),
    ("M8_pol_ne_v_strokah_predict", HAR14, "    coef, floor = fitted\n", "    coef, floor = fitted[0], None\n", "дополнительный: пол не применён к регрессорам в predict (строки обучения, валидации, прогноза)"),
    ("M9_otbor_naiVmenshij_gain", PICK, "key=lambda i: (-mean[cols[i]], i)", "key=lambda i: (mean[cols[i]], i)", "дополнительный: отбираются 12 признаков с НАИМЕНЬШИМ приростом"),
    ("M10_s2_ddof0", CORE, "np.var((y - yhat)[ok], ddof=1)", "np.var((y - yhat)[ok], ddof=0)", "дополнительный: s² с ddof = 0 (Д7: 1)"),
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
    (xd / "gains").symlink_to(R / "data/regen/gl3v/XGBTIK/gains")
    for n in ("SETKA.csv", "SETKA_T5.csv", "VHODY_SHA.csv", "POPYTKI.csv"):
        if (R / "docs/plany/xgb/tik" / n).exists():
            shutil.copy(R / "docs/plany/xgb/tik" / n, t / n)


def run(dst: Path):
    t0 = time.time()
    sel = ["tests"] if ALL else sorted(str(p.relative_to(dst)) for p in (dst / "tests").glob("test_gl3v_xgbtik_st14_*.py"))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *([] if "--no-x" in sys.argv else ["-x"]), "--no-header", *sel], cwd=dst, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(dst / "tests") + ":" + str(dst)})
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in tail if l.startswith("FAILED")]
    summ = [l for l in tail if (" passed" in l or " failed" in l or " skipped" in l) and " in " in l]
    return p.returncode, (" ; ".join(l.replace("FAILED tests/", "")[:110] for l in failed[:8]) + " | всего упало: " + str(len(failed)) + " | " + (summ[-1][:80] if summ else "") if failed else summ[-1][:170] if summ else tail[-1][:170] if tail else p.stderr[-170:]), round(time.time() - t0)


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
