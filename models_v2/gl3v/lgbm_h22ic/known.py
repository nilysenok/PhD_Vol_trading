"""Известные ответы (первая строка счёта) и сверка карточек с REGISTR.md.

`base`: ENS.K М17 dev 0,434424 (код слоёв `lgbm_h22bag.score`), H22-60.BAG 0,459742 из сохранённого ряда и BAG8 (b = 1…8) 0,459145 из рядов членов.
`run`: единственная группа на все 234 столбца даёт F3 и MON побитно (шаг 2017, зерно 42, весь набор) к сохранённым `T3c3.NOES.h22.s42`, `T3c11.M22.h22.s42`; F3 ступени H22-72 при b = 1
побитно равен ряду H22-60 (`lgbm_h22bag.store`). `groups`: группы покрывают столбцы матрицы без пересечений.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22bag import score as SB, store as BS
from models_v2.gl3v.lgbm_h22ic import define as D, train
from models_v2.gl3v.lgbm_h22n import ens, known as K, panel
from models_v2.gl3v.lgbm_irao import probe as P

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/gipotezy_h22_r14"
OUT = REPO / "data/regen/gl3v_lgbm/h22ic"
BAG_DIR = REPO / "data/regen/gl3v_lgbm/h22bag"
SAVED = {"F3": "T3c3.NOES.h22.s42.parquet", "MON": "T3c11.M22.h22.s42.parquet"}
M17_BAG, M17_BAG8 = 0.459742, 0.459145


def base(root) -> int:
    w = SB.build_world(root)
    b = SB.base_line(w)
    saved = pd.read_parquet(BAG_DIR / "BAG_ALL.h22.dev.parquet")
    m_bag = ens.own_m17(w["D"], ens.align(w["D"], saved))
    pr = panel.build_matrix(root)[0]
    SB.bag_series(root, w, SB.Keys(pr, w["D"]), {}, "BAG8", range(1, 9))
    m8 = ens.own_m17(w["D"], w["S"]["BAG8.ALL"])
    ok = abs(b["m17_ensk"] - SB.M17_ENSK) < SB.TOL and abs(m_bag - M17_BAG) < SB.TOL and abs(m8 - M17_BAG8) < SB.TOL and b["dlnf_ens"] == 0.0
    print(f"base: М17 ENS.K = {b['m17_ensk']:.6f} (ожидается {SB.M17_ENSK}); H22-60.BAG из сохранённого ряда = {m_bag:.6f} (ожидается {M17_BAG}); BAG8 из рядов b = 1…8 = {m8:.6f} "
          f"(ожидается {M17_BAG8}); max |Δ ln F| слоёв: {b['dlnf_ens']}")
    print("base: OK" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def groups(root) -> int:
    cols = data.feature_names("diss")
    g = D.groups(cols)
    mon14, rand7 = D.mono_vector(D.MON14, cols), D.mono_vector(D.RAND7, cols)
    ok = len(g[0]) == 23 and len(g[1]) == 211 and sum(mon14) == 14 and sum(rand7) == 7 and len(set(D.MON14)) == 14 and set(D.RAND7).isdisjoint(data.OWN_FEATURES)
    print(f"groups: {'OK' if ok else 'РАСХОЖДЕНИЕ'} ({len(g[0])} + {len(g[1])} = {len(cols)}; MON14 {sum(mon14)}; RAND7 {sum(rand7)})")
    return 0 if ok else 1


def run(root) -> int:
    pr, X, y, cols = panel.build_matrix(root)
    ok, test = True, P.split(pr, 2017)[2]
    one_group = [list(range(len(cols)))]
    for member, name in SAVED.items():
        res = P.fit_model(pr, X, y, cols, 2017, 42, mono=(member == "MON"), interaction_constraints=one_group)
        mine = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=P.f_of(res["raw"]))
        sv = load.read_series(root, load.T3 + name)
        d, keys_ok, bit = K.diff(mine, sv[sv["date"].dt.year == 2017])
        print(f"known: {member} s42 шаг 2017 с единственной группой на 234 столбца: строк {len(mine)}, деревьев {res['n_trees']}, max |Δ ln F| к сохранённому ряду = {d}, ключи совпали: {keys_ok}, побитно: {bit}")
        ok = ok and keys_ok and bit and d == 0.0
    res = train.fit_one("H22-72", "F3", pr, X, y, cols, 2017, 42, 1)
    ref = BS.load_raw("F3", 2017, 42, 1, panel.data_sha(root), BS.code_sha())
    same = np.array_equal(res["raw"], ref)
    print(f"known: F3 ступени H22-72 (b = 1, шаг 2017, зерно 42) = ряд H22-60 побитно: {same}; max |Δ| = {float(np.abs(res['raw'] - ref).max())}")
    print("known: DONE" if ok and same else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok and same else 1


def cards_bad(doc: Path = DOC, data_dir: Path = OUT) -> list:
    """Список расхождений (пусто — OK): sha файлов из REGISTR.md; ряды кандидата не старше регистрации."""
    reg = (Path(doc) / "REGISTR.md").read_text()
    bad = []
    for fid, rel, sha in re.findall(r"^\| (\S+) \| `([^`]+)` \| ([0-9a-f]{64}) \|", reg, re.M):
        p = REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(f"{fid}: sha не совпал")
    m = re.search(r"REGISTERED_AT: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) MSK", reg)
    if not m:
        return bad + ["нет REGISTERED_AT"]
    t0 = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=3))).timestamp()
    if Path(data_dir).exists():
        bad += [f"{p.name}: старше регистрации" for p in sorted(Path(data_dir).glob("H22-7*.json")) if p.stat().st_mtime < t0]
    return bad
