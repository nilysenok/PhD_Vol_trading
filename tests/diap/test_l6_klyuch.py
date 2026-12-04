"""L13: ключевая ставка по датам вступления в силу — склейка файла владельца и файла 2025–2026 (отказ при расхождении и без общих дат),
отрезки, где ряд печати ей не равен (известный ответ, знак, равенство), справочные строки «ставка по датам вступления на всём периоде»
и записанные таблицы l6_stavka / l6_stavka_rashozhdeniya между собой."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_a_tablicy as A  # noqa: E402
import l6_klyuch as K  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_stavka as V  # noqa: E402
from a_obshchee import LAST, Otkaz  # noqa: E402

Y = R.Y


def _fajl(tmp_path, imya, strok):
    f = tmp_path / imya
    f.write_text("data_vstupleniya,stavka_pct\n" + "".join(f"{d},{v}\n" for d, v in strok) + "# источник: тест\n", encoding="utf-8")
    return f


def _fajly(tmp_path, vtoroj):
    a = _fajl(tmp_path, "vladelec.csv", [("2024-09-16", 19.0), ("2024-10-28", 21.0), ("2025-06-09", 20.0)])
    return a, _fajl(tmp_path, "vtoroj.csv", vtoroj)


def test_l6_klyuch_sklejka_vladelec_do_poslednej_daty_potom_vtoroj_fajl(tmp_path):
    a, b = _fajly(tmp_path, [("2024-10-28", 21.0), ("2025-06-09", 20.0), ("2025-07-28", 18.0), ("2026-02-16", 15.5)])
    kl = K.klyuchevaya_stavka(a, b)
    assert kl["2024-10-27"] == 19.0 and kl["2024-10-28"] == 21.0  # до начала второго файла — только файл владельца
    assert kl["2025-07-27"] == 20.0 and kl["2025-07-28"] == 18.0  # после последней даты владельца (09.06.2025) — второй файл
    assert kl.index.min() == pd.Timestamp("2024-09-16") and kl.index.max() == LAST and not kl.isna().any()
    assert 15.5 not in set(kl) and kl.index.is_unique  # строка 16.02.2026 позже границы не применяется; дат не задвоено


@pytest.mark.parametrize("strok", [[("2024-10-28", 20.0), ("2025-06-09", 20.0)],  # расходятся в начале общего отрезка
                                   [("2024-10-28", 21.0), ("2025-06-09", 19.0)]])  # расходятся на последней дате владельца
def test_l6_klyuch_raskhozhdenie_na_obshchih_datah_otkaz(tmp_path, strok):
    a, b = _fajly(tmp_path, strok)
    with pytest.raises(Otkaz, match="файлы расходятся"):
        K.klyuchevaya_stavka(a, b)


def test_l6_klyuch_net_obshchih_dat_otkaz(tmp_path):
    a, b = _fajly(tmp_path, [("2025-07-28", 18.0)])  # второй файл начинается после последней даты владельца: сверять нечего
    with pytest.raises(Otkaz, match="нет общих дат"):
        K.klyuchevaya_stavka(a, b)


def _ryad(znach):
    """Ряд ставки (доля годовых) на торговых датах 21–28.10.2024 (6 дат) — по одному значению на дату."""
    return pd.Series(znach, index=pd.bdate_range("2024-10-21", periods=len(znach)))


def test_l6_klyuch_otrezki_rashozhdeniya_izvestnyj_otvet_i_znak():
    r = _ryad([0.18, 0.18, 0.18, 0.21, 0.21, 0.21])
    kl = pd.Series([19.0, 19.0, 18.0, 21.0, 20.0, 20.0], index=r.index)  # даты 1–2: ряд 18 при 19; 3–4: равны; 5–6: ряд 21 при 20
    t = K.otrezki_rashozhdeniya(r, kl)
    assert t.values.tolist() == [["2024-10-21", "2024-10-22", 18.0, 19.0, -1.0, 2], ["2024-10-25", "2024-10-28", 21.0, 20.0, 1.0, 2]]
    assert list(t.columns) == K.RASH_COLS


def test_l6_klyuch_otrezok_rezhetsya_pri_smene_klyuchevoj_pri_toj_zhe_stavke_ryada():
    r = _ryad([0.21] * 4)
    t = K.otrezki_rashozhdeniya(r, pd.Series([20.0, 20.0, 19.0, 19.0], index=r.index))
    assert t[["klyuchevaya_stavka_pct", "raznost_pp", "chislo_dat"]].values.tolist() == [[20.0, 1.0, 2], [19.0, 2.0, 2]]


def test_l6_klyuch_ryad_raven_klyuchevoj_pustaya_tablica_a_net_klyuchevoj_otkaz():
    r = _ryad([0.18, 0.21])
    ravna = K.otrezki_rashozhdeniya(r, pd.Series([18.0, 21.0], index=r.index))
    assert ravna.empty and list(ravna.columns) == K.RASH_COLS
    with pytest.raises(Otkaz, match="нет значения на 1 датах"):  # дата без ключевой ставки — не «равно»
        K.otrezki_rashozhdeniya(r, pd.Series([18.0], index=r.index[:1]))


def _pozicii():
    """AAA лонг и BBB без позиций, 24.12.2025–09.01.2026 (периоды 1 и 2 — одни данные: P1 режется конструкцией весов по годам)."""
    dt = pd.bdate_range("2025-12-24", "2026-01-09")
    a = pd.DataFrame({"date": dt, "ticker": "AAA", "position": 1.0, "daily_gross_return": 0.001})
    return pd.concat([a, a.assign(ticker="BBB", position=0.0, daily_gross_return=0.0)], ignore_index=True)


def test_l6_klyuch_stroki_sharpe_osnovnoj_ryad_protiv_ryada_dissertacii_izvestnyj_otvet_i_raznost():
    """Было: stroki_klyuch(dd, rf, kl) — Шарп при ключевой (kl, %) против ряда расчёта rf (21 %). Теперь stroki_klyuch(dd, rf_osnovnoj, rf_dis):
    основной столбец — основной ряд (16 %), база и двойник — ряд диссертации (21 %), delta = основной − диссертации."""
    d = _pozicii()
    dd = {p: {"S5": d, "S6": d} for p in ("P1", "P2")}
    dis = pd.Series(0.21, index=pd.date_range("2025-12-01", "2026-02-03"))
    osn = dis - 0.05  # основной ряд 16 %
    rows = pd.DataFrame(V.stroki_klyuch(dd, osn, dis))
    assert len(rows) == 6 and set(rows["tip"]) == {"stavka_vstuplenie_ves_period"}
    assert set(rows[rows.strategiya == "S5"]["skhema"]) == {V.EW, V.W2} and set(rows[rows.strategiya == "S6"]["skhema"]) == {V.EW}
    for r in rows.itertuples():
        yrs = Y.OOS_YEARS if r.period == "P1" else R.YEARS
        f = (lambda x: R.portfel_pechat("S5", d, x, yrs)) if r.skhema == V.W2 else (lambda x: R.portfel_ravnye(d, x, yrs))
        assert r.sharpe_stavka == pytest.approx(Y.metrics(f(dis - 0.05))["sharpe"], abs=1e-12)  # ставка 16 %, не 0,16 п. п. и не 1600 %
        assert r.bazovyj_sharpe_stavka == pytest.approx(Y.metrics(f(dis))["sharpe"], abs=1e-12)
        assert r.sharpe_stavka_ryad_dissertacii == pytest.approx(r.bazovyj_sharpe_stavka, abs=1e-12) and r.delta_ryad_dissertacii == 0
        assert r.delta == pytest.approx(r.sharpe_stavka - r.bazovyj_sharpe_stavka, abs=1e-12) and r.delta != 0
    ravno = pd.DataFrame(V.stroki_klyuch(dd, dis, dis))  # основной ряд = ряду диссертации — разность ровно нуль
    assert (ravno["delta"].abs() < 1e-12).all()


# ── записанные таблицы ─────────────────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not (A.OUT / "l6_stavka_rashozhdeniya.csv").exists(), reason="нет таблиц l6")
def test_l6_klyuch_tablicy_na_diske_soglasovany_i_bez_pometki_net_istochnika():
    st, rs = pd.read_csv(A.OUT / "l6_stavka.csv"), pd.read_csv(A.OUT / "l6_stavka_rashozhdeniya.csv")
    assert not st["klyuchevaya_pometka"].fillna("").str.contains("нет источника").any()
    assert st["klyuchevaya_stavka_po_datam_vstupleniya"].notna().all() and st["ryad_raven_klyuchevoj"].isin(["да", "нет"]).all()
    assert len(rs) > 0 and (rs["raznost_pp"].abs() > 1e-9).all()
    assert (rs["raznost_pp"] - (rs["stavka_pechati_pct"] - rs["klyuchevaya_stavka_pct"])).abs().max() < 1e-6  # печать минус ключевая
    for r in rs.itertuples():  # каждое расхождение лежит в отрезке l6_stavka, помеченном «нет»; даты — только расчётные
        vnutri = st[(st["data_nachala"] <= r.data_nachala) & (st["data_konca"] >= r.data_konca)]
        assert len(vnutri) == 1 and vnutri.iloc[0]["ryad_raven_klyuchevoj"] == "нет"
    ne = st[st["ryad_raven_klyuchevoj"] == "нет"]
    assert all(((rs["data_nachala"] >= s.data_nachala) & (rs["data_konca"] <= s.data_konca)).any() for s in ne.itertuples())
    assert rs["data_konca"].max() <= str(LAST.date())
    osen = rs[rs["data_nachala"] == "2024-09-16"]  # ключевая 19 % с 16.09.2024 (файл владельца), в ряду печати 18 % до 25.10.2024
    assert len(osen) == 1 and tuple(osen.iloc[0][["stavka_pechati_pct", "klyuchevaya_stavka_pct", "data_konca"]]) == (18.0, 19.0, "2024-10-25")
