"""Известные ответы (первая строка счёта), сверка карточек с REGISTR.md и запись / сверка KLASSIFIKACIYA.csv.

`base`: ENS.K М17 dev 0,434424 (код слоёв `lgbm_h22bag.score`) и H22-60.BAG 0,459742 из сохранённого ряда `data/regen/gl3v_lgbm/h22bag/BAG_ALL.h22.dev.parquet`.
`run`: тождественная матрица ступени «ID» = матрица `panel.build_matrix` побитно; F3 и MON, шаг 2017, зерно 42, весь набор — побитно равны сохранённым `T3c3.NOES.h22.s42`, `T3c11.M22.h22.s42`.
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
from models_v2.gl3v.lgbm_h22bag import score as SC, train
from models_v2.gl3v.lgbm_h22n import ens, known as K, panel
from models_v2.gl3v.lgbm_h22s import define as D, matrix as M
from models_v2.gl3v.lgbm_irao import probe as P

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/gipotezy_h22_r11"
OUT = REPO / "data/regen/gl3v_lgbm/h22s"
BAG_DIR = REPO / "data/regen/gl3v_lgbm/h22bag"
SAVED = {"F3": "T3c3.NOES.h22.s42.parquet", "MON": "T3c11.M22.h22.s42.parquet"}
M17_BAG = 0.459742


def base(root) -> int:
    w = SC.build_world(root)
    b = SC.base_line(w)
    saved = pd.read_parquet(BAG_DIR / "BAG_ALL.h22.dev.parquet")
    m_bag = ens.own_m17(w["D"], ens.align(w["D"], saved))
    ok = abs(b["m17_ensk"] - SC.M17_ENSK) < SC.TOL and abs(m_bag - M17_BAG) < SC.TOL and b["dlnf_ens"] == 0.0
    print(f"base: М17 ENS.K = {b['m17_ensk']:.6f} (ожидается {SC.M17_ENSK}); H22-60.BAG из сохранённого ряда = {m_bag:.6f} (ожидается {M17_BAG}); max |Δ ln F| слоёв: {b['dlnf_ens']}")
    print("base: OK" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def run(root) -> int:
    pr0, X0, y0, c0 = panel.build_matrix(root)
    pr, X, y, cols = M.build(root, "ID")
    same = cols == c0 and np.array_equal(X, X0) and np.array_equal(y, y0) and M.rows_sha(pr) == M.rows_sha(pr0)
    print(f"known: тождественная матрица (234 × {len(pr)}) = матрица действующих членов побитно: {same}")
    ok = same
    for member, name in SAVED.items():
        res = train.fit_one(member, pr, X, y, cols, 2017, 42, 0)
        test = P.split(pr, 2017)[2]
        mine = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=P.f_of(res["raw"]))
        sv = load.read_series(root, load.T3 + name)
        d, keys_ok, bit = K.diff(mine, sv[sv["date"].dt.year == 2017])
        print(f"known: {member} s42 шаг 2017: строк {len(mine)}, деревьев {res['meta']['n_trees']}, max |Δ ln F| = {d}, ключи совпали: {keys_ok}, побитно: {bit}")
        ok = ok and keys_ok and bit and d == 0.0
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def classify(check: bool, doc: Path = DOC) -> int:
    """Запись KLASSIFIKACIYA.csv (пока нет REGISTR.md) или сверка: файл = таблица кода и sha = REGISTR.md."""
    path, text = Path(doc) / "KLASSIFIKACIYA.csv", D.table().to_csv(index=False)
    if not check:
        if (Path(doc) / "REGISTR.md").exists():
            print("отказ: REGISTR.md уже есть, KLASSIFIKACIYA.csv после регистрации не перезаписывается")
            return 2
        path.write_text(text)
        print(f"classify: write {path.name}")
        return 0
    t = D.table()
    sha_ok = bool(re.search(rf"\| `[^`]*KLASSIFIKACIYA.csv` \| {hashlib.sha256(path.read_bytes()).hexdigest()} \|", (Path(doc) / "REGISTR.md").read_text()))
    ok = path.exists() and path.read_text() == text and sha_ok and len(t) == 211
    print(f"classify: {'OK' if ok else 'РАСХОЖДЕНИЕ'} (столбцов {len(t)}: стационарных {int((t['класс'] == 'стационарный').sum())}, уровней {int((t['класс'] == 'уровень').sum())}; "
          f"входов: " + ", ".join(f"{s} {len(D.plan(s, data.feature_cols()))}" for s in D.STAGES) + f"; sha в REGISTR.md: {sha_ok})")
    return 0 if ok else 1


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
        bad += [f"{p.name}: старше регистрации" for p in sorted(Path(data_dir).glob("H22-6*.json")) if p.stat().st_mtime < t0]
    return bad
