"""Т-006, Л29: проверки календарной шкалы для `cel.py --check`: столбцы `*_k` реестра и `cel/vorota_k.csv` против пересчёта (по сохранённым рядам; бары ворот не читаются)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

RET_TOL, TPY_TOL = 0.06, 0.03      # реестр: допуск множителя против пересчёта по рядам (п.п. доходности; сделок в год): у IRAO в разработке на 10 дней меньше; наблюдено ≤ 0,050 и ≤ 0,019
RET_TOL_V, TPY_TOL_V = 0.06, 0.03  # ворота: ret_k по рядам против ret × (среднее число дней бумаги / 252) / лет (п.п.; сделок в год); наблюдено ≤ 0,037 и ≤ 0,019


def close(a, b, tol=K.TOL):
    """Значения файла (строки) равны: пусто = пусто; числа — с допуском tol (относительным при |x| > 1); иначе текст."""
    if a == "" or b == "":
        return a == b
    try:
        x, y = float(a), float(b)
    except ValueError:
        return a == b
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def check_reestr_k(df):
    """Столбцы ret_k, tpy_k, mera_k, K_k: равны пересчёту (множитель, отставания, соседи); сохранённые ряды: число дней как у множителя, ret_k и tpy_k по рядам близки к множителю."""
    if "ret_k" not in df:
        return ["реестр: нет столбцов ret_k, tpy_k, mera_k, K_k (`cel.py --kal`)"]
    days = K.dev_days()
    want, bad = K.kal_values(df, K.dev_factor(days)), []
    for c, v in want.items():
        if max(abs(df[c] - df["name"].map(v))) > 1e-9:
            bad.append(f"реестр: {c} не совпадает с пересчётом")
    by = df.set_index("name")
    for d in sorted(p for p in R.CEL.iterdir() if (p / "daily.parquet").exists()):
        wc, _ = R.load_series(d / "daily.parquet")
        rows = M.rows_of(wc, *R.WIN["full"])
        n = np.array([float((rows & wc.M[:, j]).sum()) for j in range(len(D.TICKERS))])
        if not np.array_equal(n, days):
            bad.append(f"{d.name}: число дней бумаг ряда не равно множителю реестра")
            continue
        st = K.stats_kal(wc, rows, K.DEV_YEARS)
        r = by.loc[d.name]
        if abs(st["ret_k"] - r["ret_k"]) > RET_TOL or abs(st["tpy_k"] - r["tpy_k"]) > TPY_TOL:
            bad.append(f"{d.name}: ret_k, tpy_k по ряду {st['ret_k']:.3f}, {st['tpy_k']:.3f} != {r['ret_k']:.3f}, {r['tpy_k']:.3f}")
    return bad


def check_vs_old(k, row, dop, series_dir):
    """Основной период строки `k` против прежних файлов: Шарп, экспозиция, просадка по правилу — `vorota.csv`; wr_t, dd_port — `vorota_dop.csv` (если есть); ret_k — против ret × сессий / 252 / лет."""
    bad = []
    for s in K.STRATS:
        for key, old, src in (("sharpe", "sharpe", row), ("expo", "expo", row), ("dd", "dd", row), ("wr_t", "wr_t", dop), ("dd_port", "dd_port", dop)):
            o = (src or {}).get(f"{s}_{old}", "")
            if o != "" and not close(k[f"{s}_{key}"], o, 1e-6):
                bad.append(f"vorota_k.csv: открытие {k['num']} {s} {key}: {k[f'{s}_{key}']} != {o}")
        w = R.load_series(Path(series_dir) / f"{row[s.lower()]}.parquet")[0]
        n = np.mean([float((M.rows_of(w, "2022-01-03", "2026-02-03") & w.M[:, j]).sum()) for j in range(len(D.TICKERS))])
        want = (float(row[f"{s}_ret"]) * n / 252 / float(k["years"]), float(row[f"{s}_tpy"]) * n / 252 / float(k["years"]))
        got = (float(k[f"{s}_ret_k"]), float(k[f"{s}_tpy_k"]))
        if abs(got[0] - want[0]) > RET_TOL_V or abs(got[1] - want[1]) > TPY_TOL_V:
            bad.append(f"vorota_k.csv: открытие {k['num']} {s} ret_k, tpy_k {got} != ret, tpy × сессий / 252 / лет {want}")
    return bad


def check_vorota_k(vorota, kfile, dop, kr):
    """`vorota_k.csv`: у каждого открытия ровно три строки в порядке периодов; значения равны пересчёту по сохранённым рядам; основной период сверен с `vorota.csv` и `vorota_dop.csv`."""
    rows, krows = K.read_csv_rows(vorota), K.read_csv_rows(kfile)
    if not krows:
        return ["vorota_k.csv: нет файла (`cel.py --kal-vorota`)"]
    dops, bad = {d["num"]: d for d in dop}, []
    if [(r["num"], r["period"]) for r in krows] != [(r["num"], p[0]) for r in rows for p in K.PERIODS]:
        return [f"vorota_k.csv: {len(krows)} строк, а нужно {len(K.PERIODS)} на каждое из {len(rows)} открытий в порядке периодов"]
    for i, r in enumerate(rows):
        series_dir = Path(vorota).parent / "vorota" / r["num"]
        for got, want in zip(krows[3 * i:3 * i + 3], K.opening_rows(r, series_dir, kr)):
            bad += [f"vorota_k.csv: открытие {r['num']} {got['period']} {c}: {got[c]} != {K.fmt(want.get(c))}" for c in K.HEAD if not close(got[c], K.fmt(want.get(c)))]
        bad += check_vs_old(krows[3 * i], r, dops.get(r["num"]), series_dir)
    return bad


def check_kal(df, vorota=None, kfile=None, kr=None):
    """Все проверки шкалы для `--check`."""
    import cel_vorota as V
    vorota = vorota or V.VOROTA
    kfile = kfile or Path(vorota).parent / K.NAME
    if kr is None:
        import chest_lib as CL
        kr = CL.kr_diss()
    import cel_bd as BD
    return check_reestr_k(df) + check_vorota_k(vorota, kfile, V.read_dop(Path(vorota).parent / V.DOP_NAME)[1], kr) + BD.check_bd(vorota, Path(vorota).parent / BD.NAME, kr)    # Л31а: и «без дивидендов»
