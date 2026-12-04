"""A: общий модуль L6 и L7 (a_obshchee) — каждая функция по известному ответу и отказы: даты после 03.02.2026,
ставка без покрытия периода, нечитаемый файл. Без сети и без данных проекта: синтетика в tmp_path."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import a_obshchee as G  # noqa: E402
import l3_proverka as pr  # noqa: E402

D22 = pd.bdate_range("2022-01-03", periods=60)  # обучающее окно: 60 дней 2022 года
D23 = pd.bdate_range("2023-01-02", periods=10)  # тестовый год


def _pozicii():
    """A: ±1 % через день, B: ±2 % через день в 2022 (std B вдвое больше); в 2023 — A +0,3 %, B +0,6 % каждый день.
    Позиций нет: чистая доходность = валовая, комиссии нет."""
    znak = np.where(np.arange(60) % 2 == 0, 1.0, -1.0)
    rows = []
    for tk, a, b in (("A", 0.01, 0.003), ("B", 0.02, 0.006)):
        rows += [pd.DataFrame({"date": D22, "ticker": tk, "position": 0.0, "daily_gross_return": znak * a}),
                 pd.DataFrame({"date": D23, "ticker": tk, "position": 0.0, "daily_gross_return": b})]
    return pd.concat(rows, ignore_index=True)


def _rf():
    return pd.Series(0.0, index=D22.union(D23))


def _csv(tmp_path, strok, imya="st.csv"):
    p = tmp_path / imya
    p.write_text("data_vstupleniya,stavka_pct\n" + "".join(f"{d},{v}\n" for d, v in strok), encoding="utf-8")
    return p


def test_obshchee_sha256_izvestnyj_otvet(tmp_path):
    f = tmp_path / "abc.bin"
    f.write_bytes(b"abc")
    assert G.sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    g = tmp_path / "bolshoj.bin"
    g.write_bytes(b"xyz" * 1_000_000)  # больше блока чтения 1 МиБ
    assert G.sha256(g) == hashlib.sha256(b"xyz" * 1_000_000).hexdigest()


def test_obshchee_proverit_daty_otkaz_posle_granicy_i_granica_dopustima():
    d = pd.DataFrame({"date": pd.to_datetime(["2026-02-02", "2026-02-03"]), "x": [1, 2]})
    assert G.proverit_daty(d, "тест") is d  # ровно 03.02.2026 допустимо
    pozdno = pd.DataFrame({"date": pd.to_datetime(["2026-02-03", "2026-02-04"]), "x": [1, 2]})
    for tip in (ValueError, pr.OtkazVhoda):  # L6 ловит ValueError, L7 — OtkazVhoda
        with pytest.raises(tip, match="2026-02-04"):
            G.proverit_daty(pozdno, "тест")
    s_indeksom = pozdno.set_index("date")  # msp_positions: дата — индекс
    with pytest.raises(G.Otkaz):
        G.proverit_daty(s_indeksom, "индекс")
    G.proverit_daty(d.iloc[:0], "пусто")  # пустой вход не падает


def test_obshchee_chitat_parquet_s_pozdnej_stroki_otkaz_bez_obrezki(tmp_path):
    ok = pd.DataFrame({"date": pd.to_datetime(["2026-02-02", "2026-02-03"]), "v": [1, 2]})
    ok.to_parquet(tmp_path / "ok.parquet")
    assert len(G.chitat(tmp_path / "ok.parquet")) == 2
    pd.concat([ok, pd.DataFrame({"date": pd.to_datetime(["2026-02-04"]), "v": [3]})]).to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(G.Otkaz, match="1 строк с датой после 2026-02-03"):
        G.chitat(tmp_path / "bad.parquet")  # отказ, а не чтение двух годных строк


def test_obshchee_portfel_inv_vol_izvestnyj_otvet():
    """σ(B) = 2σ(A): веса 1/σ — A 2/3, B 1/3; в 2023 портфель 2/3·0,003 + 1/3·0,006 = 0,004 (перепутанные веса дали бы 0,005)."""
    p = G.portfel_vesa(_pozicii(), _rf(), "W2_InvVol", years=[2023])
    assert len(p) == 10 and np.allclose(p["portfolio_return"], 0.004, atol=1e-12)
    ew = G.portfel_vesa(_pozicii(), _rf(), "W1_EW", years=[2023])
    assert np.allclose(ew["portfolio_return"], 0.0045, atol=1e-12)  # равные веса: (0,003 + 0,006) / 2


def test_obshchee_portfel_pervyj_god_ravnye_vesa_bez_obucheniya():
    """2022: до года меньше 30 строк — равные веса даже для W2_InvVol: (a + 2a)/2 = ±1,5 %."""
    p = G.portfel_vesa(_pozicii(), _rf(), "W2_InvVol", years=[2022])
    znak = np.where(np.arange(60) % 2 == 0, 1.0, -1.0)
    assert np.allclose(p["portfolio_return"].values, znak * 0.015, atol=1e-12)


def test_obshchee_portfel_pechat_skhema_po_strategii_i_gody_bez_strok_propuskayutsya():
    d, rf = _pozicii(), _rf()
    assert np.allclose(G.portfel_pechat("S5", d, rf, [2023])["portfolio_return"], 0.004, atol=1e-12)  # W2_InvVol
    assert np.allclose(G.portfel_pechat("S6", d, rf, [2023])["portfolio_return"], 0.0045, atol=1e-12)  # W1_EW
    a = G.portfel_vesa(d, rf, "W2_InvVol", years=[2023])
    b = G.portfel_vesa(d, rf, "W2_InvVol", years=[2023, 2030])  # 2030 строк нет — молча пропущен, как в печати
    pd.testing.assert_frame_equal(a, b)
    assert G.YEARS == [2022, 2023, 2024, 2025, 2026]


def test_obshchee_portfel_komissiya_na_vhode():
    """Вход в позицию 1 в первый день: net = gross − 1·comm; портфель по двум бумагам с равными весами."""
    d = pd.DataFrame({"date": list(D22[:2]) * 2, "ticker": ["A", "A", "B", "B"], "position": [1.0, 1.0, 0.0, 0.0],
                      "daily_gross_return": 0.0})
    p = G.portfel_vesa(d, _rf(), "W1_EW", years=[2022], comm=0.01)
    assert p["portfolio_return"].iloc[0] == pytest.approx(-0.005) and p["portfolio_return"].iloc[1] == pytest.approx(0.0)
    assert p["portfolio_exposure"].iloc[0] == pytest.approx(0.5)


def test_obshchee_portfel_otkaz_pri_pozdnej_date():
    d = _pozicii()
    d.loc[d.index[-1], "date"] = pd.Timestamp("2026-02-04")
    with pytest.raises(G.Otkaz):
        G.portfel_vesa(d, _rf(), "W1_EW", years=[2023])


def test_obshchee_stavka_stupenchataya_i_pokrytie(tmp_path):
    f = _csv(tmp_path, [("2021-12-01", 8.5), ("2022-02-28", 20.0), ("2026-02-03", 16.0)])
    r, pozdnie = G.chitat_stavku(f, pd.bdate_range("2022-01-03", "2026-02-03"))
    assert pozdnie == 0 and r.index.max() == G.LAST and r["2026-02-03"] == pytest.approx(0.16)
    assert r["2022-01-03"] == pytest.approx(0.085) and r["2022-03-01"] == pytest.approx(0.20)
    assert G.stavka_iz_faila(f).equals(r)


def test_obshchee_stavka_ne_pokryvaet_period_otkaz_ne_bfill(tmp_path):
    f = _csv(tmp_path, [("2024-10-28", 21.0), ("2025-12-22", 16.0)])  # как файл проекта: начинается с 28.10.2024
    dni = pd.bdate_range("2022-01-03", "2026-02-03")
    for tip in (pr.OtkazVhoda, ValueError):
        with pytest.raises(tip, match="не покрывает"):
            G.chitat_stavku(f, dni)
    with pytest.raises(ValueError, match="ряд начинается 2024-10-28"):
        G.stavka_iz_faila(f)
    assert G.chitat_stavku(f)[0].index.min() == pd.Timestamp("2024-10-28")  # без dni — календарь-хвост, проверки нет


def test_obshchee_stavka_dyra_vnutri_perioda_otkaz(tmp_path):
    r = pd.Series([0.2, 0.2], index=pd.to_datetime(["2022-01-03", "2022-01-10"]))
    with pytest.raises(G.Otkaz, match="не покрывает"):
        G.proverit_pokrytie(r, pd.DatetimeIndex(["2022-01-03", "2022-01-05"]), "тест")  # 05.01 в ряду нет
    G.proverit_pokrytie(r, pd.DatetimeIndex(["2022-01-03", "2022-01-10"]), "тест")  # оба дня есть — отказа нет


def test_obshchee_stavka_pozdnie_stroki_schitayutsya_ili_otkaz(tmp_path):
    f = _csv(tmp_path, [("2021-12-01", 8.5), ("2026-02-03", 16.0), ("2026-02-16", 15.5)])
    r, pozdnie = G.chitat_stavku(f)
    assert pozdnie == 1 and r.index.max() == G.LAST and r.iloc[-1] == pytest.approx(0.16)  # 15,5 не применена
    with pytest.raises(G.Otkaz, match="после 2026-02-03"):
        G.stavka_iz_faila(f)  # файл владельца: поздняя дата — отказ


def test_obshchee_stavka_vstuplenie_soobshchaet_v_stderr(tmp_path, capsys):
    s = G.stavka_vstuplenie(_csv(tmp_path, [("2025-12-22", 16.0), ("2026-02-16", 15.5)]))
    assert s.index.max() == G.LAST and s.iloc[-1] == pytest.approx(0.16)
    assert "1 шагов позже 2026-02-03" in capsys.readouterr().err


def test_obshchee_stavka_plohoj_fajl_otkaz(tmp_path):
    with pytest.raises(G.Otkaz, match="не читается"):
        G.chitat_stavku(tmp_path / "net_takogo.csv")
    (tmp_path / "pusto.csv").write_text("", encoding="utf-8")
    with pytest.raises(G.Otkaz, match="не читается"):
        G.chitat_stavku(tmp_path / "pusto.csv")
    (tmp_path / "stolbcy.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(G.Otkaz, match="нет столбцов"):
        G.chitat_stavku(tmp_path / "stolbcy.csv")
    (tmp_path / "nan.csv").write_text("data_vstupleniya,stavka_pct\n2022-01-03,\n", encoding="utf-8")
    with pytest.raises(G.Otkaz, match="пустые значения"):
        G.chitat_stavku(tmp_path / "nan.csv")
    with pytest.raises(G.Otkaz, match="нет строк до"):
        G.chitat_stavku(_csv(tmp_path, [("2026-03-01", 10.0)], "tolko_pozdno.csv"))


def test_obshchee_stavka_csv_i_parquet_odinakovy(tmp_path):
    f = pd.DataFrame({"data_vstupleniya": ["2022-01-03", "2025-06-01"], "stavka_pct": [21.0, 20.0]})
    f.to_csv(tmp_path / "a.csv", index=False)
    f.to_parquet(tmp_path / "a.parquet")
    a, b = (G.chitat_stavku(tmp_path / n)[0] for n in ("a.csv", "a.parquet"))
    pd.testing.assert_series_equal(a, b)
    assert a["2025-03-01"] == pytest.approx(0.21) and a["2025-07-01"] == pytest.approx(0.20)


def test_obshchee_stavka_rascheta_s_faylom_vozvrashchaet_ryad_i_chislo_pozdnih(tmp_path):
    f = _csv(tmp_path, [("2021-12-01", 10.0), ("2022-02-28", 20.0), ("2026-02-16", 15.5)])
    r, pozdnie = G.stavka_rascheta(f, pd.bdate_range("2022-01-03", "2026-02-03"))
    assert pozdnie == 1 and r["2022-01-03"] == pytest.approx(0.10) and r.index.max() == G.LAST
    with pytest.raises(pr.OtkazVhoda):
        G.stavka_rascheta(_csv(tmp_path, [("2024-10-28", 21.0)], "k.csv"), pd.bdate_range("2022-01-03", "2026-02-03"))


def test_obshchee_stavka_dissertacii_ryad_pechati_potom_osnovnoj(monkeypatch):
    pech = pd.Series([0.1, 0.1], index=pd.to_datetime(["2025-12-29", "2025-12-30"]))
    osn = pd.Series([0.16, 0.16, 0.17], index=pd.to_datetime(["2025-12-30", "2025-12-31", "2026-01-01"]))
    monkeypatch.setattr(G, "stavka_hranimaya", lambda: pech)
    monkeypatch.setattr(G, "stavka_osnovnaya", lambda dni=None: osn)
    assert list(G.stavka_dissertacii().round(2)) == [0.1, 0.1, 0.16, 0.17]  # 30.12 — из ряда печати, не из основного


def test_obshchee_hashi_stavki(tmp_path, monkeypatch):
    f, osn, p1 = (_csv(tmp_path, [("2022-01-03", x)], n) for x, n in ((10.0, "st.csv"), (11.0, "osn.csv"), (12.0, "msp.csv")))
    monkeypatch.setattr(G, "F_MSP_POS", p1)
    monkeypatch.setattr(G, "F_STAVKA_OSN", osn)
    bazovye = {"stavka_osnovnaya_sha256": G.sha256(osn), "stavka_p1_sha256": G.sha256(p1)}
    assert G.hashi_stavki(None) == bazovye and G.hashi_stavki(f) == {**bazovye, "stavka_fajl_sha256": G.sha256(f)}
