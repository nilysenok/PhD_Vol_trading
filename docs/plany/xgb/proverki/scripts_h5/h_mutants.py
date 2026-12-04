"""(е) Мутанты в КОПИИ модуля автора `h5_calc.py` (только scratch): ловят ли тесты автора `test_gl3v_xgbfix_h5_calc.py` и `test_gl3v_xgbfix_h5_doc.py`.
Механизм: плагин pytest подменяет в sys.modules `models_v2.gl3v.xgbfix.h5_calc` копией с одной правкой; контроль — копия без правки (обязана пройти). Дерево автора не меняется.
Пишет VH5_H_MUTANTS.csv."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vh5lib as V  # noqa: E402

SRC = V.ROOT / "models_v2/gl3v/xgbfix/h5_calc.py"
TESTS = ["tests/test_gl3v_xgbfix_h5_calc.py", "tests/test_gl3v_xgbfix_h5_doc.py"]
PLUG = '''import importlib.util, os, sys


def pytest_configure(config):
    import models_v2.gl3v.xgbfix as pkg
    spec = importlib.util.spec_from_file_location("models_v2.gl3v.xgbfix.h5_calc", os.environ["H5_MUT_FILE"])
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    pkg.h5_calc = m
'''
MUTANTS = {
    "control_no_change": ("", ""),
    "M1_first_seed_instead_of_mean_of_losses": (
        '    if w == "dev":\n        return core.pair_losses(fa["dev"], fb["dev"], H, "dev")',
        '    fa, fb = ({k: v[:1] for k, v in x.items()} for x in (fa, fb))\n    if w == "dev":\n        return core.pair_losses(fa["dev"], fb["dev"], H, "dev")'),
    "M2_strict_by_forecast_date_5_calendar_days": (
        '"strict": LR.by_target(full, tp)[0]',
        '"strict": [f[f["date"] <= pd.Timestamp("2025-12-26")].reset_index(drop=True) for f in full]'),
    "M3_rel_pct_base_swapped": ("return 100.0 * (a / b - 1.0)", "return 100.0 * (b / a - 1.0)"),
    "M4_two_sided_p_equals_2_p1": ('"p_two": 2.0 * min(p1, pr) if ok else None', '"p_two": 2.0 * p1 if ok else None'),
    "M5_gate_without_3pct_buffer": ("    gate = S.gate()\n", "    gate = S.target()\n"),
    "M6_d1_pooled_over_rows_instead_of_mean_of_years": ('float(evalq.d1(L, ["a"], tuple(ys))["a"])', 'float(evalq.d2(L, ["a"], tuple(ys))["a"])'),
    "M7_dev_window_by_forecast_year_instead_of_target": (
        '        return core.pair_losses(fa["dev"], fb["dev"], H, "dev")', '        return core.pair_losses(fa["full"], fb["full"], H, "full").query("year <= 2021").reset_index(drop=True)'),
}


CHK = '''import sys
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
import mutplug
mutplug.pytest_configure(None)
from models_v2.gl3v.xgbfix import h5_main
sys.exit(h5_main.main(["--check"]))
'''


def pytest_run(env, extra):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "mutplug", *TESTS, "--no-header", *extra], cwd=V.ROOT, env=env, capture_output=True, text=True)
    fails = [ln.split(" - ")[0].replace("FAILED ", "") for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    return r.returncode, fails


def main():
    V.SCRATCH.mkdir(parents=True, exist_ok=True)
    (V.SCRATCH / "mutplug.py").write_text(PLUG)
    (V.SCRATCH / "chk_mut.py").write_text(CHK)
    src = SRC.read_text()
    rows = []
    for name, (old, new) in MUTANTS.items():
        if old:
            assert src.count(old) == 1, f"{name}: фрагмент найден {src.count(old)} раз"
        f = V.SCRATCH / f"h5_calc_{name}.py"
        f.write_text(src.replace(old, new) if old else src)
        env = {**os.environ, "H5_MUT_FILE": str(f), "PYTHONPATH": str(V.SCRATCH), "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        rc_all, f_all = pytest_run(env, [])
        rc_syn, f_syn = pytest_run(env, ["-k", "not real"])
        rc_chk = subprocess.run([sys.executable, "-W", "ignore", str(V.SCRATCH / "chk_mut.py")], cwd=V.ROOT, env=env, capture_output=True, text=True).returncode
        rows.append({"mutant": name, "pytest_all_rc": rc_all, "failed_all": len(f_all), "pytest_synthetic_only_rc": rc_syn, "failed_synthetic_only": len(f_syn),
                     "h5_main_check_rc": rc_chk, "caught_by_tests": (rc_all != 0) if old else None, "caught_by_synthetic_tests": (rc_syn != 0) if old else None,
                     "caught_by_check": (rc_chk != 0) if old else None, "failing_tests": " | ".join(f_all)[:300]})
        print(rows[-1])
    V.save_csv(pd.DataFrame(rows), "VH5_H_MUTANTS.csv")


if __name__ == "__main__":
    main()
