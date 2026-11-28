"""Р4-NI2, п. 1: одно определение многозерновой версии — среднее потерь по зёрнам (толкование (61), мутация № 222 (а)).

Файл КЛ-ряда хранит зёрна столбцами `f_s0, f_s1, …`; прежний `read_frame` брал только первое. Известный ответ — на синтетике: потери трёх зёрен разные, ответ — их среднее."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import core, series as S

TICKERS = [f"T{i:02d}" for i in range(17)]


def make_file(path, shift=(0.0, 0.2, -0.1), seed=1):
    """Ряд на 2017–2021 (рабочие дни) для 17 бумаг; прогнозы зёрен — rv·exp(shift_s + шум): потери зёрен различны."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", "2021-12-24")
    d = pd.DataFrame([(t, x) for t in TICKERS for x in dates], columns=["ticker", "date"])
    d["rv"] = np.exp(np.random.default_rng(0).normal(-1.0, 0.3, len(d)))  # факт один у всех файлов
    d["tp"] = d["date"] + pd.Timedelta(days=1)
    for i, s in enumerate(shift):
        d[f"f_s{i}"] = d["rv"] * np.exp(s + rng.normal(0, 0.1, len(d)))
        d[f"c_s{i}"] = 1.0
    d.to_parquet(path)
    return d


def version(path):
    return {"series": [str(path)], "kl": "KL0", "model": "M", "series_id": "x"}


def qlike(rv, f):
    return rv / f - np.log(rv / f) - 1


def seed_means_ok() -> None:
    """Проверка (61): число кадров = числу зёрен; потеря пары = среднее потерь зёрен, а не первого зерна."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "KAL.X.KL1.dev.h1.parquet"
        d = make_file(p)
        frames = S.version_frames({**version(p), "series": [str(p)]}, "dev")
        assert len(frames) == 3, f"кадров {len(frames)} вместо 3 зёрен"
        ref = make_file(Path(td) / "ref.parquet", shift=(0.0,), seed=2)
        with mock.patch.object(core.evalu, "window", lambda L, h, w: L):  # синтетические бумаги вне панели t⁺: окно по t⁺ не применяется
            L = core.pair_losses(frames, S.version_frames(version(Path(td) / "ref.parquet"), "dev"), 1, "dev")
        want = np.mean([qlike(d["rv"], d[f"f_s{i}"]) for i in range(3)], axis=0)
        got = L.merge(d[["date", "ticker"]].assign(w=want, first=qlike(d["rv"], d["f_s0"])), on=["date", "ticker"])
        assert len(got) == len(d) > 0, "пара пуста"
        assert np.allclose(got["a"], got["w"], rtol=1e-12), "потеря пары не равна среднему потерь зёрен"
        assert not np.allclose(got["a"], got["first"], rtol=1e-6), "совпала с первым зерном"


def test_seed_columns_all_become_frames_and_loss_is_mean():
    seed_means_ok()


def test_single_seed_file_stays_one_frame(tmp_path):
    p = tmp_path / "one.parquet"
    make_file(p, shift=(0.0,))
    assert len(S.version_frames(version(p), "dev")) == 1


def test_mutation_first_seed_only_is_caught(monkeypatch):
    """Мутант № 222 (а): кадр только первого зерна — `seed_means_ok` обязан упасть."""
    orig = S.read_frames
    monkeypatch.setattr(S, "read_frames", lambda p: orig(p)[:1])
    with pytest.raises(AssertionError):
        seed_means_ok()


def test_read_frame_keeps_first_seed_contract(tmp_path):
    """`read_frame` (один кадр, первое зерно) остаётся для потребителей одного файла: `us.sel`, тест подмены строки 2026."""
    p = tmp_path / "k.parquet"
    d = make_file(p)
    assert np.allclose(S.read_frame(p)["f"], d["f_s0"])
