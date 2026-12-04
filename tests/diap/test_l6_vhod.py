"""L6: входы — отказ при поздних датах и при ставке, не покрывающей период; выбор периода не сдвигает позицию.

Отказ = ValueError в коде и код возврата 2 в main (--stavka проверяется до чтения позиций, поэтому реальные данные не нужны).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_a_tablicy as A  # noqa: E402
import l6_vhod as I  # noqa: E402


def _csv(tmp_path, strok, imya="st.csv"):
    p = tmp_path / imya
    p.write_text("data_vstupleniya,stavka_pct\n" + "".join(f"{d},{v}\n" for d, v in strok), encoding="utf-8")
    return p


# ── --stavka: покрытие периода и даты ──────────────────────────────────────────────
def test_l6_stavka_ne_pokryvaet_period_otkaz(tmp_path):
    p = _csv(tmp_path, [("2024-10-28", 21.0), ("2025-12-22", 16.0)])  # как файл проекта: начинается с 28.10.2024
    with pytest.raises(ValueError, match="ряд начинается 2024-10-28"):
        I.stavka_iz_faila(p)


def test_l6_stavka_main_kod_2(tmp_path, capsys):
    assert A.main(["--stavka", str(_csv(tmp_path, [("2024-10-28", 21.0)]))]) == 2
    assert "ОТКАЗ" in capsys.readouterr().err
    assert A.main(["--stavka", str(_csv(tmp_path, [("2021-12-01", 8.5), ("2026-02-16", 15.5)], "pozdnyaya.csv"))]) == 2


def test_l6_stavka_pokryvaet_period_prinyata(tmp_path):
    s = I.stavka_iz_faila(_csv(tmp_path, [("2021-12-01", 8.5), ("2022-02-28", 20.0), ("2026-02-03", 16.0)]))
    assert s["2022-01-03"] == pytest.approx(0.085) and s["2022-03-01"] == pytest.approx(0.20) and s.index.max() == I.LAST
    assert s["2026-02-03"] == pytest.approx(0.16)


def test_l6_stavka_hvost_proekta_obrezaetsya_yavno(tmp_path, capsys):
    """Календарь проекта: шаги позже границы не используются, об этом сообщение (не молчаливая обрезка)."""
    s = I.stavka_vstuplenie(_csv(tmp_path, [("2025-12-22", 16.0), ("2026-02-16", 15.5)]))
    assert s.index.max() == I.LAST and s.iloc[-1] == pytest.approx(0.16)
    assert "1 шагов позже 2026-02-03" in capsys.readouterr().err


def test_l6_hash_stavki_v_vhodah(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "sha256", lambda p: "h:" + Path(p).name)
    p = _csv(tmp_path, [("2021-12-01", 8.5)], "moya_stavka.csv")
    v = A.vhody(p).set_index("vhod")
    assert v.loc["--stavka (файл ставки расчёта)", "sha256"] == "h:moya_stavka.csv"
    assert "--stavka (файл ставки расчёта)" not in A.vhody().set_index("vhod").index


def test_l6_sha256_fajla(tmp_path):
    import hashlib
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc" * 1000)
    assert I.sha256(f) == hashlib.sha256(b"abc" * 1000).hexdigest()


# ── даты: поздняя строка во входе — отказ main с кодом 2 ───────────────────────────────
def test_l6_vhod_s_pozdnej_datoj_main_kod_2(tmp_path, monkeypatch, capsys):
    p = tmp_path / "wf.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-02-04"]), "ticker": "AAA", "strategy": "S5_PivotPoints",
                  "position": 1.0, "daily_gross_return": 0.0}).to_parquet(p)
    monkeypatch.setattr(I, "F_WF", p)
    assert A.main([]) == 2
    assert "после 2026-02-03" in capsys.readouterr().err


# ── выбор периода не меняет позицию и доходность (сдвиг позиции на день в vybrat_period ловится) ────────
def _vhod_periodov():
    dt = pd.bdate_range("2021-12-27", "2026-02-10")
    rng = np.random.RandomState(3)
    out = [pd.DataFrame({"date": dt, "ticker": tk, "position": rng.choice([-1.0, 0.0, 1.0], len(dt)),
                         "daily_gross_return": rng.normal(0, 0.01, len(dt))}) for tk in ("BBB", "AAA")]
    return pd.concat(out, ignore_index=True).sample(frac=1.0, random_state=1).reset_index(drop=True)  # перемешан


def _ozhidaemoe(d, a, b):
    return d[(d["date"] >= a) & (d["date"] <= b)].sort_values(["ticker", "date"]).reset_index(drop=True)


def proverka_perioda(fn):
    d = _vhod_periodov()
    for per, (a, b) in I.PERIODS.items():
        pd.testing.assert_frame_equal(fn(d, per), _ozhidaemoe(d, a, b))


def _mut_sdvig_pozicii(d, per):
    r = I.vybrat_period(d, per)
    r["position"] = r.groupby("ticker")["position"].shift(1).fillna(0.0)  # позиция на день позже, доходность прежняя
    return r


def _mut_period_na_den_shire(d, per):
    a, b = I.PERIODS[per]
    return _ozhidaemoe(d, a - pd.Timedelta(days=7), b)  # захватывает 27–31.12.2021


def test_l6_vybor_perioda_ne_sdvigaet_pozicii():
    proverka_perioda(I.vybrat_period)
    d = I.vybrat_period(_vhod_periodov(), "P1")
    assert d["date"].min() >= I.START and d["date"].max() <= I.P1_END
    assert d["ticker"].is_monotonic_increasing


@pytest.mark.parametrize("mut", [_mut_sdvig_pozicii, _mut_period_na_den_shire])
def test_l6_vybor_perioda_mutant_lovitsya(mut):
    with pytest.raises(AssertionError):
        proverka_perioda(mut)
