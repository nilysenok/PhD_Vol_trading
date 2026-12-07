"""Ц13б: столбец бара `ind_izm` (ДОП4 раздел 2, строка Ц13б раздела 10). Синтетика с известным ответом в tmp_path; настоящих файлов и периода
проверки тест не читает, в сеть не ходит."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ц15в: каталог кода — из C_DIAP_SKRIPTY (мутации в копии каталога загружаются), иначе рабочая копия; как в test_c_c11_predel.py
sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as C  # noqa: E402
import c_indeks as IX  # noqa: E402
import test_c_dannye as TD  # noqa: E402

D = "2021-12-20"  # понедельник; прошлый день индекса — пятница 17.12.2021


def _ryad(d, imya="close"):
    return pd.Series(list(d.values()), index=pd.DatetimeIndex(list(d)), dtype="float64", name=imya)


def _izm(indeks, dni, bary):
    v = pd.DatetimeIndex(bary)
    return IX.stolbec(v, v.normalize(), _ryad(indeks), _ryad(dni))


def _zapisat(put, rows):
    """IMOEX с настоящей схемой: `begin`, `end` — строки; `rows` — [(начало, close)]."""
    r = []
    for t, c in rows:
        t = pd.Timestamp(t)
        r.append({"begin": t.strftime("%Y-%m-%d %H:%M:%S"), "end": (t + pd.Timedelta(minutes=9, seconds=59)).strftime("%Y-%m-%d %H:%M:%S"),
                  "open": c, "close": c, "high": c + 1, "low": c - 1, "value": 1.0, "volume": 0})
    pd.DataFrame(r).to_parquet(put)
    return put


# ---------------------------------------------------------------- ручные примеры

def test_ind_izm_ruchnoj_primer_m10():
    """I0 = 100 (пятница), индекс 10:00 → 99, 10:10 → 98: бар 10:00 — 0, 10:10 — −0,01, 10:20 — −0,02. Ловушки: значения `imoex_dni` самого
    дня и позже (I0 строго раньше), вчерашний бар 18:40 (97)."""
    r = _izm({"2021-12-17 18:40": 97.0, D + " 10:00": 99.0, D + " 10:10": 98.0},
             {"2021-12-17": 100.0, D: 50.0, "2021-12-21": 77.0}, [D + " 10:00", D + " 10:10", D + " 10:20"])
    np.testing.assert_allclose(r, [0.0, -0.01, -0.02], atol=1e-12)
    assert r.dtype == np.float64


def test_ind_izm_h1_bar_1100_beret_bar_1050():
    """H1: бар 11:00 — закрытие бара индекса 10:50 (закрыт до бара сигнала), бар 10:00 — 0."""
    ind = {"%s %02d:%02d" % (D, 10 + k // 6, 10 * (k % 6)): 100.0 + k for k in range(51)}  # 10:00 … 18:20, значение 100 + k
    bary = ["%s %02d:00" % (D, h) for h in range(10, 19)]
    r = _izm(ind, {"2021-12-17": 100.0}, bary)
    assert r[0] == 0.0 and r[1] == pytest.approx(0.05)  # 11:00 → 10:50 → k = 5
    np.testing.assert_allclose(r[1:], [(99 + 6 * (h - 10)) / 100 - 1 for h in range(11, 19)], atol=1e-12)


def test_ind_izm_obryv_indeksa_beret_poslednij_zakrytyj():
    """Индекс оборван в 12:10 (его последний бар): бары бумаги 15:00 и 17:50 берут 12:10, каким бы старым он ни был."""
    ind = {"%s %02d:%02d" % (D, 10 + k // 6, 10 * (k % 6)): 99.0 - k * 0.0 for k in range(13)}
    ind[D + " 12:10"] = 97.0
    r = _izm(ind, {"2021-12-17": 100.0}, [D + " 12:20", D + " 15:00", D + " 17:50"])
    np.testing.assert_allclose(r, [-0.03] * 3, atol=1e-12)


def test_ind_izm_net_I0_nan():
    """Нет закрытия прошлого дня индекса (до 27.08.2014 / ряд пуст) — NaN на всех барах дня, в том числе на первом."""
    bary = [D + " 10:00", D + " 11:00"]
    ind = {D + " 10:00": 99.0, D + " 10:50": 98.0}
    assert np.isnan(_izm(ind, {D: 100.0}, bary)).all()  # ряд начинается с самого дня — I0 нет
    assert np.isnan(IX.stolbec(pd.DatetimeIndex(bary), pd.DatetimeIndex(bary).normalize(), _ryad(ind), _ryad({}))).all()  # пустой ряд — без падения
    assert np.isnan(_izm({}, {D: 100.0}, bary)).all()


def test_ind_izm_pervyj_bar_dnya_bez_indeksa_nol_vchera_ne_beretsya():
    """Индекс дня начался в 10:10: бары 10:00 и 10:10 — 0,0 (о сегодняшнем дне сведений нет), вчерашний 18:40 (97) как I1 не берётся."""
    ind = {"2021-12-17 18:40": 97.0, D + " 10:10": 95.0}
    r = _izm(ind, {"2021-12-17": 100.0}, [D + " 10:00", D + " 10:10", D + " 10:20"])
    np.testing.assert_allclose(r, [0.0, 0.0, -0.05], atol=1e-12)


# ---------------------------------------------------------------- фильтр часов и граница чтения

def _fajl_indeksa(tmp):
    return _zapisat(tmp / "IMOEX.parquet", [
        ("2021-12-18 12:00", 777.0),  # суббота
        ("2021-12-17 18:40", 100.0), (D + " 09:50", 50.0), (D + " 10:00", 99.0), (D + " 10:10", 98.0), (D + " 18:40", 97.0),
        (D + " 19:00", 9999.0), (D + " 23:40", 8888.0), ("2021-12-30 12:00", 96.0), ("2021-12-31 10:00", 1.0), ("2022-01-03 10:00", 2.0)])


def test_chitat_chasy_10_18_rabochie_dni_i_granica(tmp_path):
    """Чтение: без 09:50, вечера и выходных; строки 31.12.2021 и позже в память не попадают; Series float64 по datetime64."""
    s = IX.chitat(_fajl_indeksa(tmp_path), "2021-12-30")
    assert s.dtype == np.float64 and s.index.dtype == np.dtype("datetime64[ns]") and s.index.name == "begin"
    assert [str(t) for t in s.index] == ["2021-12-17 18:40:00", D + " 10:00:00", D + " 10:10:00", D + " 18:40:00", "2021-12-30 12:00:00"]
    assert s.index.is_monotonic_increasing


def test_ind_izm_na_chitannom_fajle_bez_utrennego_bara(tmp_path):
    """Сквозь `chitat`: бар индекса 09:50 (50) не даёт −0,5 бару 10:00; вечерние бары (9999) не влияют."""
    s = IX.chitat(_fajl_indeksa(tmp_path), "2021-12-30")
    v = pd.DatetimeIndex([D + " 10:00", D + " 10:10", D + " 10:20", D + " 18:50"])
    r = IX.stolbec(v, v.normalize(), s, _ryad({"2021-12-17": 100.0}))
    np.testing.assert_allclose(r, [0.0, -0.01, -0.02, -0.03], atol=1e-12)


def test_chitat_vne_vorot_otkaz_do_chteniya(tmp_path):
    """Период проверки вне ворот — `OtkazVorot` до открытия файла (файла нет — иначе была бы другая ошибка); после 03.02.2026 — `Otkaz`."""
    net = tmp_path / "net.parquet"
    with pytest.raises(C.OtkazVorot):
        IX.chitat(net, "2022-01-03")
    with pytest.raises(C.Otkaz):
        IX.chitat(net, "2026-02-04")
    with pytest.raises(C.OtkazVorot):
        C.zagruzit("proverka", "H1", puti={"H1": tmp_path / "h1.parquet", "imoex": net}, bumagi=TD.TK)


def test_chitat_povtor_begin_otkaz(tmp_path):
    put = _zapisat(tmp_path / "i.parquet", [(D + " 10:00", 99.0), (D + " 10:00", 98.0)])
    with pytest.raises(C.Otkaz):
        IX.chitat(put, "2021-12-30")


# ---------------------------------------------------------------- не из будущего

def test_porcha_indeksa_posle_T_ne_menyaet_stolbec_do_T():
    """Порча баров индекса с началом ≥ T и закрытий дней ≥ день T не меняет `ind_izm` баров с началом ≤ T (и меняет его после T)."""
    rng = np.random.default_rng(7)
    dni = list(pd.bdate_range("2021-12-13", "2021-12-17"))
    ib = [d + pd.Timedelta(hours=h, minutes=m) for d in dni for h in range(10, 19) for m in range(0, 60, 10)]
    ind = pd.Series(3000 + rng.normal(0, 5, len(ib)), index=pd.DatetimeIndex(ib), name="close")
    imd = pd.Series(3000 + rng.normal(0, 5, len(dni)), index=pd.DatetimeIndex(dni))
    bary = pd.DatetimeIndex(ib)
    T = pd.Timestamp("2021-12-15 13:30")
    ind2, imd2 = ind.copy(), imd.copy()
    ind2[ind2.index >= T] *= 1.7
    imd2[imd2.index >= T.normalize()] *= 0.6
    a = IX.stolbec(bary, bary.normalize(), ind, imd)
    b = IX.stolbec(bary, bary.normalize(), ind2, imd2)
    do = np.asarray(bary <= T)
    np.testing.assert_array_equal(a[do], b[do])
    assert not np.allclose(a[~do], b[~do], equal_nan=True)


# ---------------------------------------------------------------- rynok: сборка, ключ, кэш

def _bary_i_imoex():
    dni = [d for d in TD.DNI_R if d <= pd.Timestamp("2021-12-30")]
    b = TD._dlinnaya(TD.TK, dni)
    return b, TD._imoex_ryad(dni), pd.Series([0.08], index=[dni[0]]), dni


def _ind_rynka(dni, mnozh=1.0):
    t = [d + pd.Timedelta(hours=h, minutes=m) for d in dni for h in range(10, 19) for m in range(0, 60, 10)]
    return pd.Series(3000.0 * mnozh + np.arange(len(t)) * 0.1, index=pd.DatetimeIndex(t), name="close")


def test_bez_indeksa_stolbcy_prezhnie_pobitno():
    """`indeks=None`: столбца `ind_izm` нет, остальные столбцы и ключ побитно те же, что при заданном индексе (без хэша ввода индекса)."""
    b, im, st, dni = _bary_i_imoex()
    hashi = {"bary": "a", "imoex": "b", "stavka": "c"}
    r0 = C.sobrat_rynok(b, im, st, "H1", "razrabotka", "2021-12-30", hashi=hashi)
    r1 = C.sobrat_rynok(b, im, st, "H1", "razrabotka", "2021-12-30", hashi=hashi, indeks=_ind_rynka(dni))
    for tk in TD.TK:
        assert "ind_izm" not in r0["bary"][tk].columns and list(r1["bary"][tk].columns) == list(r0["bary"][tk].columns) + ["ind_izm"]
        pd.testing.assert_frame_equal(r1["bary"][tk].drop(columns="ind_izm"), r0["bary"][tk])
        assert r1["bary"][tk]["ind_izm"].dtype == np.float64
    assert r0["klyuch"] == r1["klyuch"]  # ключ задают хэши входов (файл индекса — тот же IMOEX, его хэш в `hashi`)


def test_sobrat_rynok_bez_hashej_klyuch_zavisit_ot_indeksa():
    b, im, st, dni = _bary_i_imoex()
    k = [C.sobrat_rynok(b, im, st, "H1", "razrabotka", "2021-12-30", indeks=_ind_rynka(dni, m))["klyuch"] for m in (1.0, 1.0, 2.0)]
    assert k[0] == k[1] != k[2]


def test_sobrat_rynok_indeks_posle_konca_otkaz():
    b, im, st, dni = _bary_i_imoex()
    ind = _ind_rynka(dni + [pd.Timestamp("2021-12-31")])
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, st, "H1", "razrabotka", "2021-12-30", indeks=ind)


def test_zagruzit_stolbec_est_sdvig_i_kesh(tmp_path):
    """`zagruzit` читает индекс всегда: столбец последний, float64, день без I0 — NaN, 21.12: бар 10:00 — 0, бар 11:00 — 2996/3000 − 1 (индекс
    10:00 = 3000 + i − 5, закрытие дня = 3000 + i); после 30.12.2021 баров нет; из кэша — тот же результат."""
    puti = TD._sozdat(tmp_path / "d", dni=TD.DNI_R)
    r = C.zagruzit(puti=puti, bumagi=TD.TK, kesh=True)
    x = r["bary"]["AAA"]
    assert list(x.columns)[-1] == "ind_izm" and x["ind_izm"].dtype == np.float64 and x["vremya"].max().normalize() == pd.Timestamp("2021-12-30")
    den = x["den"]
    assert x.loc[den == "2021-12-20", "ind_izm"].isna().all()
    d21 = x[den == "2021-12-21"].set_index("vremya")["ind_izm"]
    assert d21[pd.Timestamp("2021-12-21 10:00")] == 0.0
    assert d21[pd.Timestamp("2021-12-21 11:00")] == pytest.approx(2996 / 3000 - 1)
    r2 = C.zagruzit(puti=puti, bumagi=TD.TK, kesh=True)
    pd.testing.assert_frame_equal(r["bary"]["AAA"], r2["bary"]["AAA"])
    assert r2["klyuch"] == r["klyuch"]


def test_podmena_fajla_indeksa_drugoj_klyuch(tmp_path):
    """Подмена файла индекса при тех же путях: другой ключ, промах кэша, новые значения `ind_izm`."""
    puti = TD._sozdat(tmp_path / "d", dni=TD.DNI_R)
    r1 = C.zagruzit(puti=puti, bumagi=TD.TK, kesh=True)
    _zapisat(puti["imoex"], [(d + pd.Timedelta(hours=h, minutes=m), 3000.0 + i + (7.0 if h == 10 else 0.0))
                             for i, d in enumerate(TD.DNI_R) for h, m in ((10, 0), (18, 40))])
    r2 = C.zagruzit(puti=puti, bumagi=TD.TK, kesh=True)
    assert r1["klyuch"] != r2["klyuch"]
    assert not np.array_equal(r1["bary"]["AAA"]["ind_izm"].to_numpy(), r2["bary"]["AAA"]["ind_izm"].to_numpy(), equal_nan=True)
    pd.testing.assert_frame_equal(r2["bary"]["AAA"], C.zagruzit(puti=puti, bumagi=TD.TK, kesh=False)["bary"]["AAA"])


def test_kluch_zavisit_ot_koda_c_indeks(tmp_path, monkeypatch):
    """В ключ входит хэш файла `c_indeks.py`: кэш прежнего кода не читается."""
    h = {"bary": "a", "imoex": "b", "stavka": "c", "dividendy": "d"}
    k0 = C._klyuch(h, "razrabotka", "H1", "2021-12-30")
    sha = C._sha_fajla
    monkeypatch.setattr(C, "_sha_fajla", lambda p: "podmena" if Path(p).name == "c_indeks.py" else sha(p))
    assert C._klyuch(h, "razrabotka", "H1", "2021-12-30") != k0
