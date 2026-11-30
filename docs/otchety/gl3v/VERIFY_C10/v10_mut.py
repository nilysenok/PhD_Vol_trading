"""VERIFY_C10, G12: мутанты в ОТДЕЛЬНОЙ копии кода автора (основное дерево не правится). Тесты автора — tests/test_gl3v_t4c10_*.py.
Копия: <scratch>/c10_mut/ = models_v2 + тесты C10 + малые входы (data/regen/gl3v/T4: C8/C9/C10 файлы копиями, прочие входы — символьные ссылки, docs/otchety/gl3v: FIX, REESTR, T4/C9, T4/C10, L0).
Запуск из каталога VERIFY_C10: python3 -W ignore v10_mut.py <scratch-dir> [имена мутантов...]. Вывод — mut_log.txt."""
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SCR = Path(sys.argv[1]) / "c10_mut"
ONLY = set(sys.argv[2:])
PKG = SCR / "models_v2/gl3v/t4c10"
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
    for f in list((REPO / "tests").glob("test_gl3v_t4c10_*.py")) + [REPO / "tests/gl3v_t4c9_helpers.py", REPO / "tests/__init__.py"]:
        if f.exists():
            shutil.copy(f, SCR / "tests" / f.name)
    t4 = SCR / "data/regen/gl3v/T4"
    t4.mkdir(parents=True)
    for f in (REPO / "data/regen/gl3v/T4").glob("T4C[89]*"):
        shutil.copy(f.resolve(), t4 / f.name)
    for f in (REPO / "data/regen/gl3v/T4").glob("T4C10*"):
        shutil.copy(f.resolve(), t4 / f.name)
    for f in (REPO / "data/regen/gl3v/T4").glob("C1_m10_tables*"):
        (t4 / f.name).symlink_to(f.resolve())
    for rel in ("FIX", "T4/C9", "T4/C10", "L0"):
        shutil.copytree(REPO / "docs/otchety/gl3v" / rel, SCR / "docs/otchety/gl3v" / rel, ignore=shutil.ignore_patterns("arhiv"), symlinks=False)
    (SCR / "moex_volatility").symlink_to((REPO / "moex_volatility").resolve())
    for p in (REPO / "data/regen/gl3v").iterdir():
        if p.name != "T4" and not (t4.parent / p.name).exists():
            (t4.parent / p.name).symlink_to(p.resolve())
    for p in (REPO / "data/regen/gl3v/T4").iterdir():
        if not (t4 / p.name).exists():
            (t4 / p.name).symlink_to(p.resolve())
    shutil.copy(REPO / "docs/otchety/gl3v/REESTR.csv", SCR / "docs/otchety/gl3v/REESTR.csv")


def run_tests(label):
    t = time.time()
    files = sorted(str(p.relative_to(SCR)) for p in (SCR / "tests").glob("test_gl3v_t4c10_*.py"))
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=no", "-rfE", *files],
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


MUTANTS = {
    "F1_close_future_in_returns": [("feat10.py", 'r = lc - g["close"].transform(lambda s, n=n: np.log(s.clip(lower=1e-12)).shift(n))', 'r = lc - g["close"].transform(lambda s, n=n: np.log(s.clip(lower=1e-12)).shift(-n))')],
    "F2_volume_mean_with_future": [("feat10.py", 'f["vol22"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(22, min_periods=10).mean())',
                                    'f["vol22"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(22, min_periods=10, center=True).mean())')],
    "F3_m10_e_next_session": [("feat10.py", 'f = f.merge(m10[["date", "ticker"] + M10_COLS], on=["date", "ticker"], how="left").sort_values(["ticker", "date"]).reset_index(drop=True)',
                               'f = f.merge(m10[["date", "ticker"] + M10_COLS], on=["date", "ticker"], how="left").sort_values(["ticker", "date"]).reset_index(drop=True)\n    f["e"] = f.groupby("ticker", sort=False)["e"].shift(-1)')],
    "W1_embargo_zero": [("walk10.py", "W.RSpec(embargo=h)", "W.RSpec(embargo=0)")],
    "W2_pool_closed_plus_week": [("walk10.py", 'P = W.closed(tp, np.datetime64(f"{Y}-01-01"))', 'P = W.closed(tp, np.datetime64(f"{Y}-01-08"))')],
    "W3_rule_one_of_three": [("walk10.py", 'key, w = decide_mean(snap["G"], keys, W.RSpec().rule_k)', 'key, w = decide_mean(snap["G"], keys, 1)')],
    "W4_min_dates_252": [("walk10.py", "MIN_DATES = 200", "MIN_DATES = 252")],
    "W5_decide_picks_best_without_admission": [("walk10.py", "return (min(ok, key=lambda k: (float(np.mean(G[k])), keys.index(k))) if ok else 0.0), w", "return min(keys, key=lambda k: (float(np.mean(G[k])), keys.index(k))), w")],
    "W6_final_fit_on_block_train_not_pool": [("walk10.py", "eta[te] = pred(X, tk, off, y, P, (n,))[n][te]", "eta[te] = pred(X, tk, off, y, T, (n,))[n][te]")],
    "L1_hg_on_core_not_hh": [("ladder10.py", '"HG": ("b0", FE.HG_COLS, "gbm", False)', '"HG": ("k", FE.HG_COLS, "gbm", False)')] if False else [("ser10.py", '"HG": ("b0", FE.HG_COLS, "gbm", False),', '"HG": ("k", FE.HG_COLS, "gbm", False),')],
    "S1_f1_weight_06_04": [("ser10.py", 'ser["F1"] = 0.5 * (ser["INT"] + ser["HG"])', 'ser["F1"] = 0.6 * ser["INT"] + 0.4 * ser["HG"]')],
    "S2_placebo_np_roll": [("ser10.py", 'return np.column_stack([ST.shifted(X[:, j], fr["tk"], fr["d"], SHIFT, fill=np.nan) for j in range(X.shape[1])])', 'return np.column_stack([np.roll(X[:, j], SHIFT) for j in range(X.shape[1])])')],
    "S3_placebo_shift_251": [("ser10.py", "SHIFT = 252", "SHIFT = 251")],
    "G1_gbm_without_init_score": [("form10.py", "init_score=np.asarray(off, float), free_raw_data=False", "free_raw_data=False")],
    "G2_gbm_no_clip": [("form10.py", "CLIP, ZCLIP = 1.5, 4.0", "CLIP, ZCLIP = 1500.0, 4.0")],
    "G3_std_ddof0": [("form10.py", "np.nanstd(X[r], axis=0, ddof=1)", "np.nanstd(X[r], axis=0, ddof=0)")],
    "G4_weights_uniform": [("form10.py", "return 1.0 / cnt[tk]", "return np.ones(len(tk))")],
    "G5_std_whole_sample_not_pool": [("walk10.py", "Z = F.std_apply(X, tk, F.std_fit(X[T], tk[T]))", "Z = F.std_apply(X, tk, F.std_fit(X, tk))")],
    "P1_c2k_roll": [("perm10.py", "return P9.perm_block(np.asarray(X), np.asarray(tk), seed, blk)", "return np.roll(np.asarray(X), 22 * (seed % 7 + 1), axis=0)")],
    "R1_order_int_first": [("ladder10.py", 'ORDER = {1: ("F1", "HG", "INT"), 22: ("HD22",)}', 'ORDER = {1: ("INT", "HG", "F1"), 22: ("HD22",)}')],
    "R2_controls_dropped_for_hg": [("ladder10.py", '"HG": ("B0", ("HGp",))', '"HG": ("B0", ())')],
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
            for x in new_f[:8]:
                P("     -", x)
    with open(HERE / "mut_log.txt", "a", encoding="utf-8") as fh:
        fh.write(f"# запуск {time.strftime('%d.%m %H:%M')}\n" + "\n".join(LOG) + "\n")
    P(f"готово за {time.time() - t0:.0f} с")
