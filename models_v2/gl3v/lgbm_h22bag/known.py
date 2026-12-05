"""Известный ответ обучения (G3) и сверка карточек с REGISTR.md (G1).

`run`: код листа (`train.fit_one`, b = 0 — весь набор строк) на шаге 2017, зерно 42 воспроизводит сохранённые `T3c3.NOES.h22.s42` (F3) и `T3c11.M22.h22.s42` (MON) побитно.
`cards_bad`: sha карточек = REGISTR.md; ни один ряд кандидата в каталоге данных не старше времени регистрации.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22bag import store, train
from models_v2.gl3v.lgbm_h22n import known as K, panel
from models_v2.gl3v.lgbm_irao import probe as P

DOC = store.REPO / "docs/plany/lgbm/gipotezy_h22_r10"
SAVED = {"F3": "T3c3.NOES.h22.s42.parquet", "MON": "T3c11.M22.h22.s42.parquet"}
YEAR, SEED = 2017, 42


def run(root) -> int:
    pr, X, y, cols = panel.build_matrix(root)
    ok = True
    for member, name in SAVED.items():
        res = train.fit_one(member, pr, X, y, cols, YEAR, SEED, 0)
        test = P.split(pr, YEAR)[2]
        mine = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=P.f_of(res["raw"]))
        saved = load.read_series(root, load.T3 + name)
        d, keys_ok, bit = K.diff(mine, saved[saved["date"].dt.year == YEAR])
        print(f"known: {member} s{SEED} шаг {YEAR}: строк {len(mine)}, деревьев {res['meta']['n_trees']}, max |Δ ln F| = {d}, ключи совпали: {keys_ok}, побитно: {bit}")
        ok = ok and keys_ok and bit and d == 0.0
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def cards_bad(doc: Path = DOC, data_dir: Path = store.OUT) -> list:
    """Список расхождений (пусто — OK): sha карточек, время регистрации раньше mtime рядов."""
    reg = (Path(doc) / "REGISTR.md").read_text()
    bad = []
    for fid, rel, sha in re.findall(r"^\| (\S+) \| `([^`]+)` \| ([0-9a-f]{64}) \|", reg, re.M):
        p = store.REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(f"{fid}: sha не совпал")
    m = re.search(r"REGISTERED_AT: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) MSK", reg)
    if not m:
        return bad + ["нет REGISTERED_AT"]
    t0 = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=3))).timestamp()
    if Path(data_dir).exists():
        bad += [f"{p.name}: старше регистрации" for p in sorted(Path(data_dir).glob("*.json")) if p.stat().st_mtime < t0]
    return bad
