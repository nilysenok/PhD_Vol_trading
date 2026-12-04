"""Пункт 6: мутационная проверка тестов автора. Для каждого мутанта: копия models_v2 + тестов xgbtik во временном каталоге, одна замена в
модуле xgbtik, запуск tests/test_gl3v_xgbtik_*.py (тесты автора, не изменялись). Репозиторий не меняется.
Запуск: OMP_NUM_THREADS=1 python3 mut_run.py <каталог-для-копий> [имена мутантов]"""
import shutil, subprocess, sys
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
W = Path(sys.argv[1])
ONLY = set(sys.argv[2:])
# (имя, файл, было, стало, описание)
MUT = [
    ("V1_mse_vmesto_qlike", "cell.py", "curve.append((i, n, _qlike(rv[va], yh)))", "curve.append((i, n, float(np.mean((y[va] - yh) ** 2))))",
     "валидация по MSE вместо QLIKE"),
    ("V2_max_vmesto_min", "cell.py", "bi, bn, bq = min(curve,", "bi, bn, bq = max(curve,", "выбор максимума QLIKE вместо минимума"),
    ("V3_final_bez_val_goda", "cell.py", 'bst = _train(best, _dm(df[fin], cols, y[fin]), bn, n_jobs)', 'bst = _train(best, _dm(df[tr], cols, y[tr]), bn, n_jobs)',
     "итоговая модель обучена на обучении настройки (без валидационного года)"),
    ("V4_val_bez_ochistki_tp", "windows.py", '"tune_val": (d >= jv) & (d < jy) & (t < jy),', '"tune_val": (d >= jv) & (d < jy),',
     "валидация без очистки по t⁺ (цели с t⁺ в прогнозном году)"),
    ("V5_ochistka_po_date_tune", "windows.py", "tune_train = t < jv", "tune_train = d < jv", "очистка настройки по дате прогноза вместо t⁺"),
    ("V6_zerno_setki", "consts.py", "GRID_SEED = 2811", "GRID_SEED = 2812", "сетка другим зерном"),
    ("V7_kesh_bez_stupeni_v_puti", "store.py", 'base = root / stage / f"{ticker}_h{h}_{year}"', 'base = root / f"{ticker}_h{h}_{year}"',
     "файлы кэша не разделены по ступеням"),
    ("V8_kesh_spec_bez_stupeni_okna", "consts.py", 'return {"stage": stage, "kind": kind, "pool": pool, "window": window, "cols": stage_cols(stage, all_cols)}',
     'return {"kind": kind, "pool": pool, "cols": stage_cols(stage, all_cols)}', "ключ кэша не учитывает ступень и окно"),
    ("V9_s2_ddof0", "cell.py", "np.var((y - yhat)[ok], ddof=1)", "np.var((y - yhat)[ok], ddof=0)", "s² с ddof=0 (Д7 требует 1)"),
    ("V10_s2_tr_na_test", "cell.py", "s2_tr = _var(rv[fin], y[fin], yhat_tr)", "s2_tr = _var(rv[te], y[te], bst.predict(_dm(df[te], cols), iteration_range=(0, bn)))",
     "s² Т2а по данным прогнозного года (утечка)"),
    ("V11_s2_val_po_final", "cell.py", "s2_val = _var(rv[va], y[va], val_hat[(bi, bn)])", "s2_val = _var(rv[va], y[va], bst.predict(_dm(df[va], cols), iteration_range=(0, bn)))",
     "s² Т2б по итоговой модели (она видела валидационный год)"),
    ("V12_dev_bez_otsechki_tdate", "ocenka.py", 'flt = [("tdate", "<=", tmax)] if tmax is not None else None', "flt = None",
     "dev-оценка без отсечки t⁺ <= 31.12.2021"),
    ("V13_T2a_bez_deleniya", "ocenka.py", '("T2a", rows["s2_tr"] / 2)', '("T2a", rows["s2_tr"])', "форма T2a: s² вместо s²/2"),
    ("V14_M17_bez_17", "ocenka.py", 'out += [(f, "M16_bez_IRAO", float(T.drop(index="IRAO")[f].mean())) for f in names if "IRAO" in T.index]',
     'out += [(f, "M16_bez_IRAO", float(T[f].mean())) for f in names if "IRAO" in T.index]', "«без IRAO» не исключает IRAO"),
    ("V15_cel_sdvig", "snimok.py", 'tg[f"y{h}"] = by["rv"].shift(-h)', 'tg[f"y{h}"] = by["rv"].shift(-1)', "цель h-го горизонта = RV следующего дня"),
    ("V16_cel_tp_sdvig", "snimok.py", 'tg[f"tp{h}"] = by["date"].shift(-h)', 'tg[f"tp{h}"] = by["date"].shift(-1)', "дата цели t⁺ не соответствует горизонту"),
    ("V17_diapazon_ne_proveren_v_final", "cell.py", "check_params(best, None if _test_ns else bn)", "pass", "проверка диапазона выбранных параметров снята"),
    ("V18_inf_ostaetsya", "snimok.py", "df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)", "pass", "±inf не заменяется на NaN"),
    ("V19_filtr_dat_snimka", "snimok.py", 'filters=[("date", "<=", last.date())])', "filters=None)", "собственные признаки читаются без отсечки по дате"),
    ("V20_tune_train_pereskok", "windows.py", "final_train = t < jy", "final_train = t < jn", "итоговое обучение захватывает год прогноза (t⁺ < 1.01.Y+1)"),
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
    for n in ("SETKA.csv", "VHODY_SHA.csv"):
        shutil.copy(R / "docs/plany/xgb/tik" / n, t / n)


def run(dst: Path):
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "tests"], cwd=dst, capture_output=True, text=True,
                       env={**__import__("os").environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in tail if l.startswith("FAILED")]
    return p.returncode, (failed[0][:160] if failed else tail[-1][:160] if tail else p.stderr[-160:])


if __name__ == "__main__":
    base = W / "base"
    skeleton(base)
    print("БАЗА (без мутации):", run(base), flush=True)
    for name, f, old, new, desc in MUT:
        if ONLY and name not in ONLY:
            continue
        d = W / name
        skeleton(d)
        pf = d / "models_v2/gl3v/xgbtik" / f
        s = pf.read_text()
        if old not in s:
            print(name, "МУТАЦИЯ НЕ ПРИМЕНИЛАСЬ"); continue
        pf.write_text(s.replace(old, new, 1))
        rc, msg = run(d)
        print(f"{name}\t{'ПОЙМАН' if rc != 0 else 'НЕ ПОЙМАН'}\t{desc}\t{msg}", flush=True)
        shutil.rmtree(d)
