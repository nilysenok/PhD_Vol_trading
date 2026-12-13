"""UPR9: боевой путь ступени целиком (ряды → КЛ → (42) → устойчивость → сложность → решение) на «ступени без изменений»: кандидат равен основе, поэтому потеря ровно 0, сокращения нет — ступень обязана быть отклонена
именно по отсутствию сокращения. Ряды пишутся во временный каталог, реестр не затрагивается; числа настоящих ступеней этим тестом не раскрываются."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.upr9 import evalr as E, lad, spec as S


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(reestr, "register", lambda *a, **k: (_ for _ in ()).throw(AssertionError("боевой реестр")))
    recorded = []
    monkeypatch.setattr(lad.reestr, "record", lambda id, q, **k: recorded.append((id, k["h"])))
    monkeypatch.setattr(lad, "need_registered", lambda cell, k: None)
    monkeypatch.setitem(S.CAND["XG1"], "D3", ("DEPTH", "без изменений (проверка пути)", {}))
    return tmp_path, recorded


def test_unchanged_step_has_zero_loss_and_is_rejected_for_no_cut_only(sandbox):
    tmp, recorded = sandbox
    base_fin, exact_fin = E.ref_frames("XG1", "base"), E.ref_frames("XG1", "exact")
    bcx = lad.base_cx("XG1")
    rec = lad.one_step("XG1", "D3", ["D3"], base_fin, exact_fin, bcx)
    v = rec["vs_base"]
    assert abs(v["loss_pct"]) < 1e-9 and v["stab"]["tickers_ok"] == 17 and v["stab"]["years_ok"] == 5 and "dm_p1" in v
    assert rec["verdict"]["accepted"] is False and rec["verdict"]["why"] == ["нет реального сокращения сложности (≥ 10 % по одной мере, рост других ≤ 2 %)"]
    assert recorded == [("UPR9.XG1.D3", 1)] and set(rec["cuts_pct"]) <= {"leaves", "trees", "features"}
    # ряд ступени равен ряду UPR8 побитно (вложение), ряд базы — тоже
    for seed, p in zip(S.SEEDS, S.base_series_paths("XG1", "dev")):
        a, b = sser.read_frame(S.series_path("XG1", "D3", "dev", seed)), sser.read_frame(p)
        assert np.array_equal(a["f"].to_numpy(), b["f"].to_numpy())


def test_series_and_meta_are_never_overwritten(sandbox):
    tmp, _ = sandbox
    cfg = S.BASE["XG1"]
    lad.compute_boost("XG1", "B", cfg, "dev")
    p = S.series_path("XG1", "B", "dev", 42)
    mtime = p.stat().st_mtime_ns
    lad.compute_boost("XG1", "B", cfg, "dev")  # повтор читает, не пишет
    assert p.stat().st_mtime_ns == mtime
    with pytest.raises(SystemExit, match="перезапись запрещена"):
        lad.gbm.compute("xgb", cfg, lad._paths("XG1", "B", "dev", cfg), S.DEV_YEARS, {})
