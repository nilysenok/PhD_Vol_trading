"""Пункт 7: мутанты на код T12_13_a (st7_cell, st7_har, st7_stages, st6_pick, st9_forms, cell) против тестов автора (tests/test_gl3v_xgbtik_st7_*, st6_*, st9_*).
Для каждого мутанта: копия models_v2 + тестов во временном каталоге, ОДНА замена, запуск pytest (тесты автора не менялись, репозиторий не меняется).
Запуск: OMP_NUM_THREADS=1 python3 mut13.py <каталог-копий> [--all-tests] [имена мутантов]  (--all-tests: все test_gl3v_xgbtik_*, для выживших)"""
import os, shutil, subprocess, sys, time
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
args = [a for a in sys.argv[1:]]
W = Path(args.pop(0))
ALL = "--all-tests" in args
ONLY = {a for a in args if not a.startswith("--")}
CELL, HAR, STG, PICK, FORMS, CORE = "st7_cell.py", "st7_har.py", "st7_stages.py", "st6_pick.py", "st9_forms.py", "cell.py"
MUT = [
    ("M01_opora_final_s_progn_godom", CELL, "bfin, c_fin, f_fin = _base(df, y, fin)\n    yhat, s2_tr = _final(", "bfin, c_fin, f_fin = _base(df, y, fin | te)\n    yhat, s2_tr = _final(",
     "опора итоговой модели (T12_13_a) оценена на строках включая прогнозный год"),
    ("M02_opora_val_s_val_godom", CELL, "btr, c_tr, f_tr = _base(df, y, tr)\n    bfin, c_fin, f_fin = _base(df, y, fin)\n    yhat, s2_tr = _final(",
     "btr, c_tr, f_tr = _base(df, y, tr | va)\n    bfin, c_fin, f_fin = _base(df, y, fin)\n    yhat, s2_tr = _final(",
     "опора модели настройки (s²-вал) оценена с валидационным годом"),
    ("M03_vybor_s_yakorem_Y_plus_1", CELL, "for a in range(2017, year + 1):", "for a in range(2017, year + 2):", "общий выбор Т12 берёт кривую якоря Y+1"),
    ("M04_base_margin_ne_v_prognoze", CELL, "yhat = bst.predict(_mk(df, te, cols, bfin), iteration_range=(0, n))", "yhat = bst.predict(_dm(df[te], cols), iteration_range=(0, n))",
     "base_margin не передан в прогноз прогнозного года"),
    ("M05_s2_obuch_bez_opory", CELL, "s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))",
     "s2_tr = cell._var(rv[fin], y[fin], bst.predict(_dm(df[fin], cols), iteration_range=(0, n)))", "s²-обуч по остаткам без опоры"),
    ("M06_obuchenie_bez_base_margin", CELL, "bst = _train(p, _mk(df, fin, cols, bfin, y), n, n_jobs)", "bst = _train(p, _dm(df[fin], cols, y[fin]), n, n_jobs)",
     "деревья итоговой модели обучены без base_margin (прогноз — с ним)"),
    ("M07_c_k_s_vmesto_s2", FORMS, 'f = np.clip(np.exp(rows["yhat"] + c * rows["s2_tr"]), EPS, None)', 'f = np.clip(np.exp(rows["yhat"] + c * np.sqrt(rows["s2_tr"])), EPS, None)',
     "c = 0,35 применён к s, а не к s²"),
    ("M08_c35_stalo_036", FORMS, '"T2c35": 0.35', '"T2c35": 0.36', "доля c формы T2c35 = 0,36"),
    ("M09_n_zhyostko_2000", CELL, "bfin, grid[pt], n, n_jobs)", "bfin, grid[pt], 2000, n_jobs)", "итоговая модель T12_13_a обучена на 2000 деревьев вместо выбранного n"),
    ("M10_s2_ddof0", CORE, "np.var((y - yhat)[ok], ddof=1)", "np.var((y - yhat)[ok], ddof=0)", "s² с ddof = 0 (Д7: 1)"),
    ("M11_vybor_tolko_posl_god", PICK, "score = np.average(np.array(means), axis=0, weights=w)", "score = np.array(means)[-1]", "общий выбор: только последний якорь, не среднее по якорям"),
    ("M12_vybor_mediana_bumag", PICK, "means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])", "means.append([float(np.median([m[k] for m in maps.values()])) for k in ks])",
     "общий выбор: медиана по бумагам вместо среднего"),
    ("M13_har_x_ge_0", HAR, "(x > 0).all(axis=1)", "(x >= 0).all(axis=1)", "опора: строки с x = 0 входят в регрессию (ln 0)"),
    ("M14_ochistka_po_date", CELL, 'm = windows.split(df["date"], df[f"tp{h}"], year, None)', 'm = windows.split(df["date"], df["date"], year, None)',
     "очистка обучения по дате прогноза, а не по дате цели t⁺"),
    ("M15_fallback_po_vsem_strokam", CELL, "coef, fb = fit(df, y, fit_mask), float(np.mean(y[fit_mask]))", "coef, fb = fit(df, y, fit_mask), float(np.mean(y))",
     "заглушка опоры (среднее ln RV) — по всем строкам, включая прогнозный год"),
    ("M16_vybor_bez_2017", CELL, "for a in range(2017, year + 1):", "for a in range(2018, year + 1):", "общий выбор без якоря 2017"),
    ("M17_istochnik_K8", STG, '"T12_13_a": ("multi", "K34", "T13_5a")', '"T12_13_a": ("multi", "K34", "T13_a")', "источник кривых T12_13_a — T13_a (сетка K8), не T13_5a"),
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
    # test_st9_ocenka_writes_eight_forms читает РЕАЛЬНЫЕ ячейки T1 (default-аргумент root не подменяется monkeypatch): копируем только якоря 2017–2021
    cdst = dst / "data/regen/gl3v/XGBTIK/cells/T1"
    cdst.mkdir(parents=True)
    for f in (R / "data/regen/gl3v/XGBTIK/cells/T1").iterdir():
        if f.stem.rsplit("_", 1)[-1] in {"2017", "2018", "2019", "2020", "2021"}:
            shutil.copy(f, cdst / f.name)
    for n in ("SETKA.csv", "SETKA_T5.csv", "VHODY_SHA.csv"):
        if (R / "docs/plany/xgb/tik" / n).exists():
            shutil.copy(R / "docs/plany/xgb/tik" / n, t / n)


def run(dst: Path):
    t0 = time.time()
    sel = ["tests"] if ALL else sorted(str(p.relative_to(dst)) for pat in ("st7_*", "st6_*", "st9_*") for p in (dst / "tests").glob(f"test_gl3v_xgbtik_{pat}.py"))
    helpers = [str(p.relative_to(dst)) for p in (dst / "tests").glob("test_gl3v_xgbtik_helpers.py")]
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "--no-header", *sel], cwd=dst, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(dst / "tests") + ":" + str(dst)})
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in tail if l.startswith("FAILED")]
    return p.returncode, (failed[0][:150] if failed else tail[-1][:150] if tail else p.stderr[-150:]), round(time.time() - t0)


if __name__ == "__main__":
    if "--no-base" not in sys.argv:  # база для полного набора (--all-tests) уже проверена: rc 0 за 286 с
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
