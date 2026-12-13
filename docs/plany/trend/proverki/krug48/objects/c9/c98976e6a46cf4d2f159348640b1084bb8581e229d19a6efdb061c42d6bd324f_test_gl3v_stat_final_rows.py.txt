"""Р4-DMF: ряды и сравнения итоговой статистики (`final_rows`): эталон — наиболее точная версия (59), ключи и цель «новая против первоначальной», источник гибрида h1, резерв h5/h22, full LightGBM h22."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import gl3v_fixt8_lib as L8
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


@pytest.mark.parametrize("h", (1, 5, 22))
def test_hybrid_channel_is_the_manifest_frame_forecast_and_nothing_after_2025(h):
    """Гибрид h: прогноз = столбец `frame.forecast` ряда из блока манифеста (свой пересчёт `L8.frame_of_block`), не B0 и не справочный; ключи FIX, годы 2017–2025; подпись называет id блока."""
    hb = L8.hybrid(h)
    (d,), sig = R.hybrid(h, "full")
    want, base = (L8.frame_of_block(hb, w)["f"].to_numpy() for w in ("f", "base"))
    assert not R.is_reserve(sig) and hb["id"] in sig and len(d) == 39488 == len(want)
    assert d["date"].max() <= pd.Timestamp("2025-12-31") and d["date"].dt.year.min() == 2017
    assert np.allclose(d["f"].to_numpy(), want, rtol=1e-12, atol=0) and not np.allclose(d["f"].to_numpy(), base, rtol=1e-9, atol=0)  # прогноз, а не B0


def card_b0_letter(h):
    """Буква B0 строки h таблицы `C4_CARD.md` — независимый разбор (не через `stat.res`)."""
    for line in (ROOT / "docs/otchety/gl3v/T4/C4/C4_CARD.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] == str(h):
            return cells[4]
    raise AssertionError(h)


@pytest.mark.parametrize("h", (1, 5, 22))
def test_reference_row_is_the_frame_ref_not_the_channel_and_absent_without_ref(h):
    """(109)/(47): справочная строка — столбец `frame.ref` того же ряда, а не канал; она есть только у горизонта, у чьего блока в манифесте есть `frame.ref` (R8: h5, резерв HAR-C).
    У каналов R9 справочного ряда нет ((125) Б3, «против ANC» не нужна): `read_hybrid(h, "ref")` — `None`, строки семейства `reserve` в плане нет, генератор не падает."""
    hb = L8.hybrid(h)
    ref_rows = [r for r in R.plan(h, "full") if r["family"] == "reserve"]
    if "ref" not in hb["frame"]:
        assert R.tek_rows.read_hybrid(h, "ref") is None and ref_rows == []
        return
    ref = R.tek_rows.read_hybrid(h, "ref")["f"].to_numpy()
    assert np.allclose(ref, L8.frame_of_block(hb, "ref")["f"].to_numpy(), rtol=1e-12, atol=0)
    assert not np.allclose(ref, L8.frame_of_block(hb, "f")["f"].to_numpy(), rtol=1e-9, atol=0)
    assert len(ref_rows) == 1 and ref_rows[0]["base"] == hb["frame"]["ref"]["label"] and not ref_rows[0]["reserve"]


def test_known_reference_row_mutant_when_ref_exists_is_caught(monkeypatch):
    """Известный ответ на синтетике: если у блока есть `frame.ref`, строка `reserve` строится из него; отсутствие ряда при заданном `ref` — не молчаливый пропуск (мутант «ref пуст» ловится)."""
    hb = L8.hybrid(5)
    fake ={**hb, "frame": {**hb["frame"], "ref": {"col": hb["frame"]["base"]["col"], "label": "синтетический справочный ряд"}}}
    monkeypatch.setattr(R.tek_rows, "hybrid_block", lambda h: fake if h == 5 else L8.hybrid(h))
    got = R.tek_rows.read_hybrid(5, "ref")
    assert got is not None and np.allclose(got["f"].to_numpy(), L8.frame_of_block(fake, "ref")["f"].to_numpy(), rtol=1e-12, atol=0)


@pytest.mark.parametrize("h", (1, 5, 22))
def test_mutation_channel_points_to_base_column_is_caught(h, monkeypatch):
    """Мутант «канал указывает на B0»: столбец прогноза подменён столбцом базы — сверка с прогнозом блока красная, с базой — зелёная (различает)."""
    hb = L8.hybrid(h)
    orig = R.tek_rows.hybrid_block
    monkeypatch.setattr(R.tek_rows, "hybrid_block", lambda hh: {**orig(hh), "frame": {**orig(hh)["frame"], "forecast": orig(hh)["frame"]["base"]["col"]}} if hh == h else orig(hh))
    (d,), _ = R.hybrid(h, "full")
    assert np.allclose(d["f"].to_numpy(), L8.frame_of_block(hb, "base")["f"].to_numpy(), rtol=1e-12, atol=0)
    assert not np.allclose(d["f"].to_numpy(), L8.frame_of_block(hb, "f")["f"].to_numpy(), rtol=1e-9, atol=0)


def test_lgb22_full_override_uses_t3c3_full_file(monkeypatch):
    got = []
    monkeypatch.setattr(S, "read_frame", lambda p: got.append(Path(p)) or [])
    v = ni_fix.most_accurate(22, "LightGBM")
    assert (v["series_id"], v["kl"]) == ("T3c3.F3", "KL0") and (22, "T3c3.F3", "KL0") in R.OVERRIDE
    R.base_frames(22, "LightGBM", "full")
    assert got == [R.LGB22] and R.LGB22.name == "T3c3.F3.full.h22.s0.parquet"


def test_real_new_old_rows_have_equal_keys_and_hybrid_h1_m17_matches_the_manifest_block():
    rows = [r for r in R.plan(1, "full") if r["family"] == "new_old"]
    assert [r["hyp"] for r in rows] == ["H1.1", "H1.2", "H1.3", "H1.7"] and all(r["data"] == "да" for r in rows)
    h17 = next(r for r in rows if r["hyp"] == "H1.7")
    assert h17["m17_new"] == pytest.approx(L8.hybrid(1)["numbers"]["m17_full"], abs=1e-9)  # М17 гибрида h1 full = число блока манифеста (пересчёт из ряда), не константа
    assert abs(h17["sum_check"]) < 1e-12
