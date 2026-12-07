"""Лист ИТ-Л3: команды второго периода 2017 — 03.02.2026 (`period2/`). Из корня копии, `OMP_NUM_THREADS=1`, `python3 -m models_v2.gl3v.xgbtik.st39_run <команда>`.

  --matrica    расширенная матрица в `period2/` (прежние строки побитно прежние; цели конца декабря 2025 = `st26_cel`; строки 2026 года), гейты G1, G2
  --opora      ряд опоры `lxc62g` на расширенной панели (три h), прежние строки побитно, гейт G3
  --gains      total_gain T6_5a якоря 2025 → `period2/gains/` (входы деревьев якоря 2026), гейт G4
  --yachejki   ячейки якоря 2026 версии (`st39_cells`), гейт G5 (`--workers`, `--threads`)
  --period     метрики версии и K14 в двух периодах (`st39_period`), гейт G6; --write / --check — `PERIOD2.md/.csv`
  --bezdannyh  ничего позже 03.02.2026 в `period2/` нет, прежние файлы на месте, гейт G9
"""
from __future__ import annotations

import sys

import pandas as pd

from . import st26_cel, st39_data as D, st39_opora as O
from .consts import HORIZONS, MATRIX

EXPECT_DEC = {1: 17, 5: 85, 22: 374}  # строк конца декабря 2025 с целью, закрытой в январе 2026 (`st26_cel.EXPECT_NEW`)
EXPECT_2026 = {1: 442, 5: 374, 22: 85}  # строки 2026 года с датой цели не позже 03.02.2026 (ряды HAR-J `Y2026`)


def matrica() -> bool:
    old = pd.read_parquet(MATRIX)
    new = D.build_matrix()
    r = D.compare_old(new, old)
    print(f"матрица period2: прежних строк {r['old']}, совпало побитно {r['same']}; новых строк {r['new_rows']}; даты {new['date'].min().date()}…{new['date'].max().date()}")
    ok = r["same"] == r["old"] and D.check_against_st26(new, old)
    dec = {h: r["added"][h] for h in HORIZONS}
    y26 = {h: int((new["date"].dt.year.eq(2026) & new[f"y{h}"].notna()).sum()) for h in HORIZONS}
    print(f"конец декабря: {dec[1]} / {dec[5]} / {dec[22]} (ожидалось 17 / 85 / 374; цели = st26_cel: {D.check_against_st26(new, old)}); 2026: {y26[1]} / {y26[5]} / {y26[22]} (ожидалось 442 / 374 / 85)")
    ok = ok and dec == EXPECT_DEC and y26 == EXPECT_2026 and dict(st26_cel.EXPECT_NEW) == EXPECT_DEC
    D.assert_limit(new)
    D.P2.mkdir(parents=True, exist_ok=True)
    new.to_parquet(D.MATRIX_P2, index=False)
    print(f"записан {D.MATRIX_P2.name}: {len(new)} строк, sha256 {D.matrix_sha()}")
    return ok


def opora() -> bool:
    from . import st34_ryad as R34
    old_panel, ext = pd.read_parquet(D.MATRIX_P2, columns=["ticker", "date"]), D.extended_panel()
    key = lambda f: set(zip(f["ticker"], f["date"]))  # noqa: E731
    if key(old_panel) != key(ext):
        raise ValueError("ключи панели опоры и расширенной матрицы различаются")
    ok = True
    for h, n, s in O.write_all(ext):
        r = O.compare(O.load(h), R34.load_opora(O.NAME, h))
        good = r["same"] == r["old"]
        ok &= good
        print(f"опора lxc62g h{h}: файл {n} строк, прежних строк {r['old']} совпало побитно {r['same']}; новых {r['new_rows']} с опорой {r['new_with']}; sha256 {s[:16]}… -> {'ok' if good else 'РАСХОЖДЕНИЕ'}")
    return ok


def _pool(fn, tasks: list, workers: int) -> bool:
    import multiprocessing as mp
    bad = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for task, err in pool.imap_unordered(fn, tasks, chunksize=1):
            if err:
                bad += 1
                print(f"ОШИБКА {task}\n{err}", flush=True)
    return bad == 0


def gains(workers: int) -> bool:
    from . import st39_cells as K
    from models_v2.gl3v.common import data
    tasks = [(t, h) for t in data.TICKERS for h in HORIZONS if not K.S6.gain_path(t, h, K.YEAR - 1, K.P2_CELLS).exists()]
    ok = _pool(K.gain_task, tasks, workers)
    n = sum(K.S6.gain_path(t, h, K.YEAR - 1, K.P2_CELLS).exists() for t in data.TICKERS for h in HORIZONS)
    print(f"gains {K.YEAR - 1}: {n} файл(ов) (к счёту было {len(tasks)})")
    return ok and n == 51


def comps_same() -> bool:
    """Компоненты входов деревьев (w0, m0, j0…j12) на прежних строках расширенной матрицы побитно прежние."""
    from .st27_cell import base_comps
    old, new = pd.read_parquet(MATRIX), pd.read_parquet(D.MATRIX_P2)
    a, b = old.join(base_comps(old)), new.join(base_comps(new))
    cols = [c for c in base_comps(old).columns]
    m = a[["ticker", "date"] + cols].merge(b[["ticker", "date"] + cols], on=["ticker", "date"], suffixes=("", "_n"))
    ok = len(m) == len(old) and all(((m[c] == m[c + "_n"]) | (m[c].isna() & m[c + "_n"].isna())).all() for c in cols)
    print(f"компоненты входов деревьев на прежних строках: {len(m)} строк, {'побитно прежние' if ok else 'РАСХОЖДЕНИЕ'}")
    return ok


def yachejki(workers: int, threads: int) -> bool:
    from . import st39_cells as K
    from models_v2.gl3v.common import data
    if not comps_same():
        return False
    print(f"скопировано файлов прежних якорей 2017–2025: {K.copy_old()}", flush=True)
    ok = _pool(K.chain_task, [(h, threads) for h in HORIZONS], workers)
    got, need = K.ready(K.make_ctx(data.feature_cols()))
    print(f"ячеек якоря {K.YEAR}: готово {got} из {need}")
    return ok and got == need


K14_ANSWER = {"p1": (0.482459, 0.729579, 0.901400), "p2": (0.483852, 0.728382, 0.901050), "t19": (0.298536, 0.407206, 0.462513)}  # ZAPISKA_CHATAM.md, до 6 знаков


def period_gates(vals: dict) -> bool:
    """G6: версия «до 2025» = VYBOR_K11 (full А, full Б, тест 2019, dev — 6 знаков); K14 = записке HAR-J в обоих периодах; цели конца декабря и ключи января–февраля."""
    ok = True
    for h in HORIZONS:
        v = vals["h"][h]
        pairs = [(v["metrics"]["full_a"], v["vybor"]["M17_full_A"]), (v["metrics"]["full_b"], v["vybor"]["M17_full_B"]), (v["metrics"]["t19"], v["vybor"]["M17_2019"]), (v["metrics"]["dev"], v["vybor"]["M17_dev"])]
        good = all(round(a, 6) == round(b, 6) for a, b in pairs) and round(v["ver"]["full_p1"], 6) == round(v["vybor"]["M17_full_A"], 6)
        k = (round(v["k14"]["full_p1"], 6), round(v["k14"]["full_p2"], 6), round(v["k14_t19"], 6))
        kgood = k == (K14_ANSWER["p1"][HORIZONS.index(h)], K14_ANSWER["p2"][HORIZONS.index(h)], K14_ANSWER["t19"][HORIZONS.index(h)])
        tgood = v["got"] == EXPECT_DEC[h] and v["left"] == EXPECT_DEC[h] and v["keys"]["keys"] and v["keys"]["n_ver"] == EXPECT_2026[h] and v["keys"]["rv_rel"] <= 1e-12
        print(f"h{h} {v['stage']} {v['form']}: версия A/Б/2019/dev {' '.join(f'{a:.6f}' for a, _ in pairs)} vs VYBOR {' '.join(f'{b:.6f}' for _, b in pairs)} -> {'совпала' if good else 'РАСХОЖДЕНИЕ'}; "
              f"K14 {k[0]:.6f} / {k[1]:.6f} / 2019 {k[2]:.6f} -> {'совпал с запиской' if kgood else 'РАСХОЖДЕНИЕ'}; цели конца декабря {v['got']}, строк 2026 {v['keys']['n_ver']} (K14 {v['keys']['n_k14']}), rv отн. {v['keys']['rv_rel']:.1e}"
              f" -> {'ok' if tgood else 'РАСХОЖДЕНИЕ'}")
        ok &= good and kgood and tgood
    return ok


def period(mode: str) -> bool:
    from . import st39_md as M
    vals = M.collect()
    ok = period_gates(vals)
    md, csv_ = M.render(vals)
    md_p, csv_p = M.OUT / "PERIOD2.md", M.OUT / "PERIOD2.csv"
    if mode == "--write":
        md_p.write_text(md)
        csv_p.write_text(csv_)
        print(f"записаны {md_p.name} ({len(md.splitlines())} строк), {csv_p.name}")
    elif mode == "--check":
        same = md_p.read_text() == md and csv_p.read_text() == csv_
        print(f"сверка PERIOD2.md/.csv: {'совпали побитно' if same else 'РАСХОЖДЕНИЕ'}")
        ok &= same
    return ok


def bezdannyh() -> bool:
    """G9: ничего позже 03.02.2026 в `period2/` нет; прежние файлы на месте (sha256 известных файлов)."""
    from . import st39_cells as K
    from .st34_ryad import R31
    from .store import sha_file
    from models_v2.gl3v.common import data
    m = pd.read_parquet(D.MATRIX_P2)
    D.assert_limit(m)
    ok = m["date"].max() == D.LIMIT
    print(f"матрица period2: макс. дата строк {m['date'].max().date()}, макс. дата цели {max(m[f'tp{h}'].max() for h in HORIZONS).date()}")
    for h in HORIZONS:
        o = O.load(h)
        ok &= o["date"].max() <= D.LIMIT
        c = pd.concat([pd.read_parquet(K.store.paths(s, t, h, K.YEAR, K.P2_CELLS)[0]) for s in K.STAGES for t in data.TICKERS])
        ok &= c["date"].max() <= D.LIMIT and c["tdate"].max() <= D.LIMIT
        print(f"h{h}: опора макс. дата {o['date'].max().date()}; ячейки 2026 макс. дата {c['date'].max().date()}, цели {c['tdate'].max().date()}")
    pre = {"matrica_234.parquet": (MATRIX, "2cc8acf8ee215991"), "opora_lxc62g_h1": (R31.path(O.NAME, 1), "3a6165713deab7c6"), "opora_lxc62g_h5": (R31.path(O.NAME, 5), "508d146f4c125536"),
           "opora_lxc62g_h22": (R31.path(O.NAME, 22), "d7d9b9b520b2102c")}
    for n, (p, pref) in pre.items():
        s = sha_file(p)
        ok &= s.startswith(pref)
        print(f"{n}: sha256 {s[:16]}… {'прежний' if s.startswith(pref) else 'ИЗМЕНЁН'}")
    print(f"отсечка панели проекта {data.CUT['full'].date()}; в расчёт — не позже {D.LIMIT.date()}")
    return bool(ok)


def proverka2025(tmp: str, year: int = 2025) -> bool:
    """Известный ответ пути period2: якорь 2025 (h 1, 5, 22; цепочка версии) пересчитан на расширенной матрице и сверен с прежними ячейками побитно (1 поток, как прежний счёт).
    С `--god 2026` — якорь 2026 пересчитан одним потоком (в `period2/cells` он считан двумя) и сверен с ячейками period2."""
    from pathlib import Path
    from . import st39_cells as K
    ok = True
    for h in HORIZONS:
        r = K.reproduce(year, h, Path(tmp) / f"h{h}", 1, K.CELLS if year <= 2025 else K.P2_CELLS)
        good = all(a == b for a, b in r.values())
        ok &= good
        print(f"якорь {year} h{h} пересчёт одним потоком: " + ", ".join(f"{s} {b} из {a}" for s, (a, b) in r.items()) + f" -> {'побитно прежние' if good else 'РАСХОЖДЕНИЕ'}")
    return ok


def main(argv: list) -> int:
    cmd = argv[0] if argv else ""
    opt = dict(zip(argv[1::2], argv[2::2]))
    if cmd == "--proverka2025":
        return 0 if proverka2025(opt["--tmp"], int(opt.get("--god", 2025))) else 1
    if cmd == "--period":
        return 0 if period(argv[1] if len(argv) > 1 else "") else 1
    if cmd == "--bezdannyh":
        return 0 if bezdannyh() else 1
    if cmd == "--matrica":
        return 0 if matrica() else 1
    if cmd == "--opora":
        return 0 if opora() else 1
    if cmd == "--gains":
        return 0 if gains(int(opt.get("--workers", 6))) else 1
    if cmd == "--yachejki":
        return 0 if yachejki(int(opt.get("--workers", 3)), int(opt.get("--threads", 2))) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
