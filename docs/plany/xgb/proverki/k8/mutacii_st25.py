"""К8-П1, пункт 3: подложенные ошибки в КОПИИ файлов листа ($TMPDIR/k8mut/base), тесты листа st25 (3 файла) — какие падают. Пакет в репозитории не меняется.
Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 run_mut.py"""
from __future__ import annotations

import os
import re
import subprocess
import sys

SRC = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/models_v2/gl3v/xgbtik/"
TREE = os.path.join(os.environ["TMPDIR"], "k8mut", "base")
DST = TREE + "/models_v2/gl3v/xgbtik/"
K, P2F, RY, SV = "st25_k14.py", "st25_p2.py", "st25_ryad.py", "st25_sverka.py"

# (номер, файл, [(было, стало)], описание, эквивалентна ли по замыслу)
MUTS = [
    ("M1", K, [("WIN_MONTHS = 62", "WIN_MONTHS = 66")], "окно 62 -> 66 мес.", False),
    ("M2", K, [("LAGS = (5, 6, 8, 10, 12)", "LAGS = (4, 6, 8, 10, 12)")], "лаг скачка 5 -> 4", False),
    ("M3", K, [("& (date < np.datetime64(d - pd.DateOffset(years=1)))", "& (date < np.datetime64(d - pd.DateOffset(years=0)))")], "правило даты: <= 31.12.(y-2) -> <= 31.12.(y-1) (маска; охрана pit_check на месте)", False),
    ("M3b", K, [("& (date < np.datetime64(d - pd.DateOffset(years=1)))", "& (date < np.datetime64(d - pd.DateOffset(years=0)))"),
                ("    if not len(tr):\n        return\n    tmax", "    return\n    tmax")], "то же (y-2 -> y-1) И охрана pit_check отключена", False),
    ("M4", K, [("K_UP = 1.25", "K_UP = 1.0")], "множитель 1,25 -> 1", False),
    ("M5", K, [("LAM = 0.625", "LAM = 0.5")], "степень 0,625 -> 0,5", False),
    ("M6", K, [("float(y.mean())", "float(np.median(y))")], "замена средним -> медианой", False),
    ("M7", K, [("cc = None if clip_idx is None else (clip_idx, float(X[tr, clip_idx].min()), float(X[tr, clip_idx].max()))", "cc = None")], "v0 (П2) без границ", False),
    ("M8", K, [("N_MIN = 100", "N_MIN = 0")], "порог пар 100 -> 0", False),
    ("M8b", K, [("N_MIN = 100", "N_MIN = 60")], "порог пар 100 -> 60 (мягче)", False),
    ("M9", K, [("return base & (tp < np.datetime64(d))", "return base & (tp < np.datetime64(d + pd.DateOffset(years=1)))")], "ранний старт: цель до 01.01.y -> до 01.01.(y+1)", False),
    ("M10", K, [("LN5 = float(np.log(5.0))", "LN5 = float(np.log(50.0))")], "порог дефекта цены x5 -> x50", False),
    ("M11", K, [("WIN_ROWS = max(22, max(LAGS) + 1)", "WIN_ROWS = max(21, max(LAGS) + 1)")], "окно дефекта 22 -> 21 строка", False),
    ("M12", K, [('s = p["rv"].where(~bad).groupby(p["ticker"], sort=False).ffill()', 's = p["rv"].where(~bad)')], "RV <= 0: подстановка последнего положительного убрана", False),
    ("M13", K, [("x.rolling(5).mean()", "x.rolling(4).mean()")], "недельное окно 5 -> 4", False),
    ("M14", K, [("x.rolling(22).mean()", "x.rolling(21).mean()")], "месячное окно 22 -> 21", False),
    ("M15", K, [("(z < lo)", "(z < 0.5 * lo)")], "нижняя граница фильтра смягчена", False),
    ("M16", K, [("y = yt[tr]\n    return", "y = yt[ticker_rows]\n    return")], "границы фильтра по ВСЕМ строкам бумаги (заглядывание)", False),
    ("M17", K, [("            if j - h >= 0:\n                f[j - h] = True", "            pass")], "дефект: строка t-h (цель на дефектном дне) не исключается", False),
    ("M18", K, [(" & (tp < np.datetime64(d))\n\n\ndef early_mask", "\n\n\ndef early_mask")], "train_mask без условия «цель до 01.01.y» (при h<=22 эквивалентна: дата <= 31.12.(y-2))", True),
    ("M19", K, [("ok = np.isfinite(raw).all(axis=1) & np.isfinite(J).all(axis=1)", "ok = np.isfinite(raw).all(axis=1)")], "пропуск скачка не исключает строку", False),
    ("M20", K, [("12 + WIN_MONTHS", "12 + WIN_MONTHS - 1")], "начало окна сдвинуто на месяц", False),
    ("M21", K, [("float(X[tr, clip_idx].min()), float(X[tr, clip_idx].max())", "float(X[ix, clip_idx].min()), float(X[ix, clip_idx].max())")], "границы v0 по всем строкам бумаги (заглядывание, П2)", False),
    ("M22", K, [("d = pd.Timestamp(int(y), 1, 1)\n        m1", "d = pd.Timestamp(int(y) + 1, 1, 1)\n        m1")], "строка года y получает регрессию якоря y+1 (обучение до 31.12.(y-1))", False),
    ("M24", P2F, [('EXTRA_COLS = ("sn0", "v0")', 'EXTRA_COLS = ("v0", "sn0")')], "П2: порядок sn0 / v0 перепутан (границы лягут на sn0)", False),
    ("M25", RY, [("if have != want:", "if False:")], "ряд на диске: sha256 не проверяется", False),
    ("M26", RY, [('check_panel(p)\n    return p', "return p")], "панель: охрана check_panel отключена", False),
    ("M27", SV, [("r - np.log(r) - 1", "r + np.log(r) - 1")], "sverka.m17: знак QLIKE перепутан (тестов на st25_sverka у листа нет)", False),
]


def run_tests():
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x" if False else "-q", "-p", "no:cacheprovider", "-p", "no:warnings", "tests", "-rf"], cwd=TREE, env=env, capture_output=True, text=True)
    fails = re.findall(r"^FAILED tests/(\S+?)::(\S+)", r.stdout, re.M)
    errs = re.findall(r"^ERROR tests/(\S+?)::?(\S*)", r.stdout, re.M)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    return fails, errs, last


def main():
    sel = sys.argv[1:]
    print("база (без мутаций):", run_tests()[2])
    caught = 0
    total = 0
    for mid, fn, reps, desc, equiv in MUTS:
        if sel and mid not in sel:
            continue
        text = open(SRC + fn, encoding="utf-8").read()
        new = text
        applied = True
        for old, nw in reps:
            if new.count(old) != 1:
                applied = False
                print(f"{mid}: ОШИБКА ПОДСТАНОВКИ, «было» встречается {new.count(old)} раз: {old[:60]!r}")
                break
            new = new.replace(old, nw)
        if not applied:
            continue
        if new == text:
            print(f"{mid}: подстановка ничего не изменила — пропущена ({desc})")
            continue
        open(DST + fn, "w", encoding="utf-8").write(new)
        try:
            fails, errs, last = run_tests()
        finally:
            open(DST + fn, "w", encoding="utf-8").write(text)
        total += 0 if equiv else 1
        hit = bool(fails or errs or "failed" in last or "error" in last)
        caught += (hit and not equiv)
        names = sorted({f"{a.replace('test_gl3v_xgbtik_', '').replace('.py', '')}::{b.split('[')[0]}" for a, b in fails + errs})
        print(f"{mid} [{desc}]{' (ЭКВИВАЛЕНТНАЯ по замыслу)' if equiv else ''}: {'ПОЙМАНА' if hit else 'НЕ ПОЙМАНА'}; {last}; падают ({len(fails) + len(errs)}): {', '.join(names)[:700]}")
    print(f"ИТОГ: поймано {caught} из {total} (без эквивалентных)")
    print("база после восстановления:", run_tests()[2])


main()
