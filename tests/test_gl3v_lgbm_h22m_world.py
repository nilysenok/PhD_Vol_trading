"""Лист В10-KALK: синтетический мир для версий `.K` — мир H22G / H22K (панель, F3, MON, свод, бары, проверенные dev-ряды) плюс календарь «как известно на d».

Календарь мира: файл проекта = все будни мира (панель — те же даты), факт один: 2019-05-01 торговый, расписание 2019 года опубликовано 2018-10-01. Поэтому на d с 01.10.2018 год 2019 виден (в прежнем правиле — с 1 января 2019):
строки декабря 2018 с t⁺ в 2019 получают дату цели; событие E5 мира K1 (гэп — первая сессия 2019, d — декабрь 2018) получает поправку. Остальные годы совпадают с прежним правилом.
Файл календаря содержит и будни после 2026-03-02 (читать их нельзя).
"""
from __future__ import annotations

import atexit
import dataclasses
import functools
import shutil
import tempfile
from pathlib import Path

import pandas as pd

import test_gl3v_lgbm_h22g_world as TW
import test_gl3v_lgbm_h22k_world as TK
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import pitcal as P
from models_v2.gl3v.lgbm_h22m import window as W

T = pd.Timestamp
PUB = T("2018-10-01")
FACTS = pd.DataFrame([(T("2019-05-01"), True, "будний", PUB, "тест", "расписание 2019 опубликовано")], columns=["date", "trading", "type", "known_from", "source", "note"])
tree = TW.tree


@functools.lru_cache(maxsize=1)
def shared() -> tuple:
    """(root, ref_root, файл календаря): мир H22K + прежний dev-ряд `H22-18.ENSK1` в `ref/h22k` + календарь мира; строится один раз."""
    root, ref = TK.shared()
    d = Path(tempfile.mkdtemp(prefix="h22m_world_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    mref = d / "ref"
    shutil.copytree(ref, mref)
    (mref / "h22k").mkdir()
    shutil.copy(TK.dev_outputs() / "data" / "H22-18.ENSK1.h22.dev.parquet", mref / "h22k" / "H22-18.ENSK1.h22.dev.parquet")
    v, _, _ = P.build(TW.DATES, FACTS)
    P.write(v, d / "kalendar_pit.csv")
    return root, mref, d / "kalendar_pit.csv"


@functools.lru_cache(maxsize=None)
def ready_data(name: str) -> Path:
    """Каталог `data` после `dev.main` и `devequal.main` версии (dev-ряд, таблица в `doc`, отметка); считается один раз за прогон при действующих подменах теста (sha календаря)."""
    from models_v2.gl3v.lgbm_h22m import dev, devequal
    root, _, _ = shared()
    d = Path(tempfile.mkdtemp(prefix="h22m_ready_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    paths = paths_in(d, name)
    assert dev.main(root, {name: paths}) == 0 and devequal.main(root, paths) == 0
    return d


def cand_for(ref_root: Path, name: str) -> W.Cand:
    """Кандидат с М17 dev прежней версии мира (на реальных данных — из отчётов H22C / H22K): считается по прежнему dev-ряду."""
    c = W.CANDS[name]
    ref = pd.read_parquet(ref_root / c.old_dev[0] / c.old_dev[1])
    return dataclasses.replace(c, m17_old_dev=run.m17_of(ref, ref["f"].to_numpy(), run.YEARS_DEV))


def paths_in(tmp: Path, name: str) -> W.Paths:
    _, ref, cal_file = shared()
    return W.Paths(cand_for(ref, name), vorota_csv=tmp / "VOROTA.csv", doc_root=tmp / "doc", data_dir=tmp / "data", ref_root=ref, cal_file=cal_file)


def allow(paths: W.Paths, sha: str, status: str = "разрешено") -> None:
    paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{paths.cand.name},{status},{sha},2026-12-04,тест\n", encoding="utf-8")
