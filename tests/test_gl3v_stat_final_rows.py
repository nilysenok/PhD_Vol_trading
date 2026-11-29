"""Р4-DMF: ряды и сравнения итоговой статистики (`final_rows`): эталон — наиболее точная версия (59), ключи и цель «новая против первоначальной», источник гибрида h1, резерв h5/h22, full LightGBM h22."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import final_rows as R, ni_fix
from models_v2.gl3v.stat import series as S

ROOT = Path(__file__).resolve().parents[1]


def fake_snap(h=1):
    ver = lambda sid, dev, rec: {"model": "X", "role": "exact", "series_id": sid, "kl": "KL0", "recommended": rec, "numbers": {"m17_dev": dev}, "series": {}}  # noqa: E731
    return {str(k): {"versions": [ver("A", 0.30, True), ver("B", 0.20, False)] if k == h else []} for k in (1, 5, 22)}


def test_base_is_most_accurate_not_recommended(monkeypatch):
    seen = []
    monkeypatch.setattr(S, "version_frames", lambda v, w: seen.append(v["series_id"]) or [])
    with S.use_snapshot(fake_snap()):
        _, bid = R.base_frames(1, "X", "full")
    assert seen == ["B"] and bid.startswith("B")  # наименьший М17 dev (0,20), хотя рекомендована A
    mutant = lambda h, model: next(v for v in S.fix_versions(h) if v["recommended"])  # noqa: E731
    monkeypatch.setattr(ni_fix, "most_accurate", mutant)  # мутант: «рекомендованная» вместо «наиболее точной»
    seen.clear()
    with S.use_snapshot(fake_snap()):
        R.base_frames(1, "X", "full")
    assert seen == ["A"]  # тест выше на мутанте падает: B != A


def test_real_bases_equal_ni_fix_definition():
    rows = [r for r in R.plan(22, "dev") if r["family"] == "main"]
    for r in rows:
        v = ni_fix.most_accurate(22, r["model"])
        assert r["base"] == f"{r['model']}: {v['series_id']} ({v['kl']})"


def fr(keys, rv=1.0, f=1.0):
    d = pd.DataFrame(keys, columns=["date", "ticker"])
    d["date"] = pd.to_datetime(d["date"])
    return [d.assign(rv=rv, f=f)[["date", "ticker", "rv", "f"]]]


def test_keys_gap_requires_full_equality_not_intersection():
    k = [("2018-01-02", f"T{i:02d}") for i in range(17)]
    assert R.keys_gap(fr(k), fr(k)) is None
    gap = R.keys_gap(fr(k), fr(k[:-1]))
    assert gap and "общих 16" in gap
    assert R.keys_gap(fr(k), fr(k + [("2018-01-03", "T00")])) is not None


def test_compare_refuses_on_key_or_target_difference_and_missing_series():
    k = [(d, f"T{i:02d}") for d in pd.bdate_range("2017-01-02", periods=30).strftime("%Y-%m-%d") for i in range(17)]
    meta = {"family": "new_old", "hyp": "H1.1", "base": "x", "model": "m", "hybrid": "s", "reserve": False}
    r = R.compare(meta, lambda: fr(k, f=0.9), lambda: fr(k[:-1], f=1.1), 1, "full", strict=True)
    assert r["data"] == "нет" and "ключи различаются" in r["note"] and "p1" not in r  # пересечение молча не берётся
    other_target = lambda: fr(k, rv=2.0, f=1.1)  # noqa: E731
    r = R.compare(meta, lambda: fr(k, f=0.9), other_target, 1, "full", strict=True)
    assert r["data"] == "нет" and "цель" in r["note"]
    r = R.compare(meta, lambda: fr(k), lambda: (_ for _ in ()).throw(S.NoSeries("нет файла x")), 1, "full")
    assert r["data"] == "нет" and "нет файла x" in r["note"]


def test_hybrid_h1_is_t4c4k_f_column_and_nothing_after_2025():
    (d,), sig = R.hybrid(1, "full")
    assert "T4C4K" in sig and not R.is_reserve(sig) and len(d) == 39488 and d["date"].max() <= pd.Timestamp("2025-12-31")
    src = pd.read_parquet(R.T4K, columns=["date", "ticker", "f_F"])
    assert np.array_equal(d["f"].to_numpy(), src["f_F"].to_numpy()) and d["date"].dt.year.min() == 2017  # f_F, а не f_H / f_L


def card_b0_letter(h):
    """Буква B0 строки h таблицы `C4_CARD.md` — независимый разбор (не через `stat.res`)."""
    for line in (ROOT / "docs/otchety/gl3v/T4/C4/C4_CARD.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] == str(h):
            return cells[4]
    raise AssertionError(h)


@pytest.mark.parametrize("h", [22])
def test_reserve_signature_h22(h):
    lab = {"H": "HAR-", "X": "XGBoost", "L": "LightGBM"}[card_b0_letter(h)]  # (67): резерв = F цикла 4 ≡ B0 из карточки, не HAR-J FINAL
    _, sig = R.hybrid(h, "full")
    assert R.is_reserve(sig) and lab in sig and "не входит" in sig  # (47): подпись «резерв = …», в таблицы достижения целей не входит
    assert "HAR-J FINAL" not in sig  # отменённый резерв (67)
    assert "LightGBM" in sig  # (67): h22 — LightGBM T3c3.F3, KL0


def test_h5_hybrid_is_anc_channel_and_reserve_is_only_b0_reference():
    """(109): h5 — канал ANC (id и ряд из блока `hybrid` манифеста), не резерв; B0 карточки (HAR-C) — справочный столбец `f_B0` того же файла, не канал."""
    import json
    hb = json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text(encoding="utf-8"))["hybrid"]
    (d,), sig = R.hybrid(5, "full")
    assert not R.is_reserve(sig) and hb["id"].split(".")[-1] in sig and "HAR-J FINAL" not in sig
    src = pd.read_parquet(ROOT / next(p for p in hb["series"] if p.endswith(".parquet")))
    assert np.array_equal(d["f"].to_numpy(), src["f"].to_numpy()) and not np.array_equal(d["f"].to_numpy(), src["f_B0"].to_numpy())
    assert card_b0_letter(5) == "H" and R.tek_rows.reserve(5)[2] == "HAR-C"  # резерв h5 по карточке — HAR-C: справочная строка (FINAL_ZH7), а не канал


def test_mutation_h5_channel_points_to_reserve_column_is_caught(monkeypatch):
    """Мутант «канал h5 указывает на резерв»: столбец f_B0 вместо f — тест выше различает (ряды не равны)."""
    path, _, lab = R.tek_rows.HYBRID_FULL[5]
    monkeypatch.setitem(R.tek_rows.HYBRID_FULL, 5, (path, "f_B0", lab))
    (d,), _ = R.hybrid(5, "full")
    src = pd.read_parquet(path)
    assert np.array_equal(d["f"].to_numpy(), src["f_B0"].to_numpy()) and not np.array_equal(d["f"].to_numpy(), src["f"].to_numpy())


def test_lgb22_full_override_uses_t3c3_full_file(monkeypatch):
    got = []
    monkeypatch.setattr(S, "read_frame", lambda p: got.append(Path(p)) or [])
    v = ni_fix.most_accurate(22, "LightGBM")
    assert (v["series_id"], v["kl"]) == ("T3c3.F3", "KL0") and (22, "T3c3.F3", "KL0") in R.OVERRIDE
    R.base_frames(22, "LightGBM", "full")
    assert got == [R.LGB22] and R.LGB22.name == "T3c3.F3.full.h22.s0.parquet"


def test_real_new_old_rows_have_equal_keys_and_hybrid_h1_m17_matches_t4_report():
    rows = [r for r in R.plan(1, "full") if r["family"] == "new_old"]
    assert [r["hyp"] for r in rows] == ["H1.1", "H1.2", "H1.3", "H1.7"] and all(r["data"] == "да" for r in rows)
    with open(ROOT / "docs/otchety/gl3v/T4/C4/H1_FIX_KEYS_F.csv", encoding="utf-8", newline="") as f:
        f_row = next(x for x in csv.DictReader(f) if x["series"] == "F")
    h17 = next(r for r in rows if r["hyp"] == "H1.7")
    assert h17["m17_new"] == pytest.approx(float(f_row["m17_O"]), abs=1e-9)  # М17 гибрида h1 full = отчёту Р4-T4C4a (0,36889)
    assert abs(h17["sum_check"]) < 1e-12
