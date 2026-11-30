"""VERIFY_C9, G12: мутанты в ОТДЕЛЬНОЙ копии кода автора (основное дерево не правится). Тесты автора — tests/test_gl3v_t4c9_*.py.
Копия: <scratch>/c9_mut/ = models_v2 + нужные tests + малые входы (data/regen/gl3v/T4: C8/C9, docs/otchety/gl3v: FIX, REESTR, T4/C9, L0). Файлы данных — копии, не ссылки: запись тестов в основное дерево невозможна.
Запуск из каталога VERIFY_C9: python3 -W ignore v9_mut.py <scratch-dir> [имена мутантов...]. Вывод — mut_log.txt."""
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SCR = Path(sys.argv[1]) / "c9_mut"
ONLY = set(sys.argv[2:])
PKG = SCR / "models_v2/gl3v/t4c9"
LOG = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def build_copy():
    if SCR.exists():
        shutil.rmtree(SCR)
    shutil.copytree(REPO / "models_v2", SCR / "models_v2", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (SCR / "tests").mkdir()
    for f in list((REPO / "tests").glob("test_gl3v_t4c9_*.py")) + [REPO / "tests/gl3v_t4c9_helpers.py"]:
        shutil.copy(f, SCR / "tests" / f.name)
    t4 = SCR / "data/regen/gl3v/T4"
    t4.mkdir(parents=True)
    for f in (REPO / "data/regen/gl3v/T4").glob("T4C[89]*"):
        shutil.copy(f.resolve(), t4 / f.name)
    for rel in ("FIX", "T4/C9", "L0"):
        shutil.copytree(REPO / "docs/otchety/gl3v" / rel, SCR / "docs/otchety/gl3v" / rel, ignore=shutil.ignore_patterns("arhiv"))
    (SCR / "moex_volatility").symlink_to((REPO / "moex_volatility").resolve())
    for p in (REPO / "data/regen/gl3v").iterdir():             # прочие входы данных — только чтение (символьные ссылки); T4 — копия
        if p.name != "T4" and not (t4.parent / p.name).exists():
            (t4.parent / p.name).symlink_to(p.resolve())
    shutil.copy(REPO / "docs/otchety/gl3v/REESTR.csv", SCR / "docs/otchety/gl3v/REESTR.csv")


def run_tests(label):
    t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=no", "-rfE", *sorted(str(p.relative_to(SCR)) for p in (SCR / "tests").glob("test_gl3v_t4c9_*.py"))],
                       cwd=SCR, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "PYTHONPATH": str(SCR), "PYTHONDONTWRITEBYTECODE": "1",
                                                                        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "HOME": str(Path.home())}, timeout=3000)
    out = r.stdout + r.stderr
    fails = re.findall(r"^FAILED (\S+)", out, flags=re.M)
    errs = re.findall(r"^ERROR (\S+)", out, flags=re.M)
    last = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    P(f"[{label}] {time.time() - t:.0f} с; rc {r.returncode}; итог: {last[-1] if last else out[-300:]}")
    return fails, errs, out


def sub(path, old, new, count=1):
    p = PKG / path
    s = p.read_text(encoding="utf-8")
    assert s.count(old) == count, (path, old[:60], s.count(old))
    p.write_text(s.replace(old, new), encoding="utf-8")


# имя -> список правок (файл, было, стало). Каждая правка применяется к чистой копии.
NEXT_P5 = '''
def _next_row(x, tk, d):
    """МУТАНТ: значение следующей сессии бумаги (прогноз дня d+1 вместо d)."""
    x = np.asarray(x, float)
    out = x.copy()
    tk, d = np.asarray(tk), np.asarray(d, "datetime64[ns]")
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i], kind="stable")]
        out[i[:-1]] = x[i[1:]]
    return out

'''
MUTANTS = {
    # --- обязательные три из задания ---
    "M1a_h5_dplus1_join_dev": [("kadr9.py", 'fr["p5"], ok = join_key(k, u5["key"], u5["series"]["F"], fr["b0"])', 'fr["p5"], ok = join_key(k, u5["key"], u5["series"]["F"], fr["b0"])\n        fr["p5"] = _next_row(fr["p5"], fr["tk"], fr["d"])'),
                               ("kadr9.py", "def join_key(", NEXT_P5 + "def join_key(")],
    "M1b_h5_dplus1_join_full": [("kadr9.py", 'fr["p5"], ok = join_key(d, d5, d5["lnf"], fr["b0"])', 'fr["p5"], ok = join_key(d, d5, d5["lnf"], fr["b0"])\n        fr["p5"] = _next_row(fr["p5"], fr["tk"], fr["d"])'),
                                ("kadr9.py", "def join_key(", NEXT_P5 + "def join_key(")],
    "M1d_h1_dplus1_hh_dev_h5": [("kadr9.py", 'fr["hh"], ok = join_key(k, u1["key"], u1["series"]["F"], fr["b0"])', 'fr["hh"], ok = join_key(k, u1["key"], u1["series"]["F"], fr["b0"])\n        fr["hh"] = _next_row(fr["hh"], fr["tk"], fr["d"])'),
                                ("kadr9.py", "def join_key(", NEXT_P5 + "def join_key(")],
    "M1c_h5_dplus1_formula_hs22": [("stupeni.py", 'p5 = fr["p5"] if p5 is None else p5\n    return (2.0 * fr["b0"] + np.asarray(p5, float)) / 3.0',
                                    'p5 = fr["p5"] if p5 is None else p5\n    p5 = _next_row(p5, fr["tk"], fr["d"])\n    return (2.0 * fr["b0"] + np.asarray(p5, float)) / 3.0'),
                                   ("stupeni.py", "def hs22(", NEXT_P5 + "def hs22(")],
    "M2a_weight_from_frame_hs22": [("stupeni.py", 'p5 = fr["p5"] if p5 is None else p5\n    return (2.0 * fr["b0"] + np.asarray(p5, float)) / 3.0',
                                    'p5 = fr["p5"] if p5 is None else p5\n    ks = np.linspace(0.0, 1.0, 21)\n    k = min(ks, key=lambda a: m17_of(fr["tk"], fr["y"], (1 - a) * fr["b0"] + a * np.asarray(p5, float)))\n    return (1 - k) * fr["b0"] + k * np.asarray(p5, float)')],
    "M2c_weight_half_hs22": [("stupeni.py", 'p5 = fr["p5"] if p5 is None else p5\n    return (2.0 * fr["b0"] + np.asarray(p5, float)) / 3.0', 'p5 = fr["p5"] if p5 is None else p5\n    return (fr["b0"] + np.asarray(p5, float)) / 2.0')],
    "M3a_control_level_dropped_levmean_zero": [("stupeni.py", "    return out\n\n\ndef pit_state_sigma", "    return out * 0.0\n\n\ndef pit_state_sigma")],
    "M3b_control_level_nonpit_whole_sample": [("stupeni.py", 'v = pd.Series(diff[i]).shift(1).rolling(win, min_periods=min_periods).mean().fillna(0.0).to_numpy()',
                                               'v = np.full(len(i), float(diff[i].mean()))')],
    "M3c_placebo_shifts_m22_not_p5": [("stupeni.py", 'return (2.0 * fr["b0"] + shifted(p5, fr["tk"], fr["d"], fill=fr["b0"])) / 3.0',
                                       'return (2.0 * shifted(fr["b0"], fr["tk"], fr["d"], fill=fr["b0"]) + np.asarray(p5, float)) / 3.0')],
    "M3d_c2k_perm_destroys_level": [("perm9.py", "        out[i] = x[i[perm_index(len(i), [seed, c], blk)]]", "        out[i] = x[i[perm_index(len(i), [seed, c], blk)]] - 0.7")],
    # --- прочие обязательные классы (контроль покрытия) ---
    "X1_join_by_tp_dev": [("kadr9.py", 'fr["p5"], ok = join_key(k, u5["key"], u5["series"]["F"], fr["b0"])', 'fr["p5"], ok = join_key(k, u5["key"], u5["series"]["F"], fr["b0"], by="tp")')],
    "X2_hg1_pool_closed_plus_one": [("stupeni.py", "pool = tpa < P.astype(\"datetime64[ns]\")", "pool = tpa < (P + 1).astype(\"datetime64[ns]\")")],
    "X3_state_sigma_whole_sample_quantile": [("stupeni.py", "past = lv[:j]", "past = lv")],
    "X4_embargo_one_in_f5cs": [("procr9.py", "EMBARGO_H = 5", "EMBARGO_H = 1")],
    "X5_f5c_weight_swapped": [("stupeni.py", "return (2.0 * np.asarray(p5, float) + np.asarray(hh, float)) / 3.0", "return (np.asarray(p5, float) + 2.0 * np.asarray(hh, float)) / 3.0")],
    "X6_kappa_f5cl": [("stupeni.py", "SHIFT, KAPPA = 252, 1.0 / 3.0", "SHIFT, KAPPA = 252, 0.5")],
    "X7_shift_np_roll": [("stupeni.py", "        if len(i) > k:\n            out[i[k:]] = x[i[:-k]]", "        out[i] = np.roll(x[i], k)")],
    "X8_dm_old_method_in_r1": [("stat9.py", "dm = dm_card(L, \"B\", \"X\", h)", "dm = dict(p1=stats.dm(L, \"B\", \"X\", h)[\"nw\"][\"p1\"], dm_hln=0.0, T=0, lag=0)")],
    "X9_c2k_np_roll": [("perm9.py", "        out[i] = x[i[perm_index(len(i), [seed, c], blk)]]", "        out[i] = np.roll(x[i], 22 * (seed % 7 + 1))")],
}

if __name__ == "__main__":
    t0 = time.time()
    build_copy()
    base_f, base_e, _ = run_tests("база (чистая копия)")
    P(f"  база: упало {len(base_f)}, ошибок {len(base_e)}", base_f[:20], base_e[:5])
    res = {}
    for name, edits in MUTANTS.items():
        if ONLY and name not in ONLY:
            continue
        orig = {}
        for path, _, _ in edits:
            orig.setdefault(path, (PKG / path).read_text(encoding="utf-8"))
        try:
            for path, old, new in edits:
                sub(path, old, new)
            f, e, _ = run_tests(name)
        except AssertionError as ex:
            P(f"[{name}] ПРАВКА НЕ ПРИМЕНИЛАСЬ: {ex}")
            f, e = None, None
        finally:
            for path, txt in orig.items():
                (PKG / path).write_text(txt, encoding="utf-8")
        res[name] = (f, e)
        if f is not None:
            new_f = sorted(set(f) - set(base_f))
            P(f"  мутант {name}: ловят {len(new_f)} тестов; ошибок сбора/выполнения новых {len(set(e) - set(base_e))}")
            for x in new_f[:12]:
                P("     -", x)
    with open(HERE / "mut_log.txt", "a", encoding="utf-8") as fh:
        fh.write(f"# запуск {time.strftime('%d.%m %H:%M')}\n" + "\n".join(LOG) + "\n")
    P(f"готово за {time.time() - t0:.0f} с")
