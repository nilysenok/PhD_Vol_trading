"""Д-008: основной ряд ставки (сборка `l7_stavka.sobrat`) и два ряда ставки рядом (основной — ключевая по датам вступления, справочный — ряд
диссертации). Известный ответ для Шарпа при двух рядах — на синтетике, формула выведена вручную."""
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import a_obshchee as G  # noqa: E402
import l6_stavka as V  # noqa: E402
import l7_ocenka as O  # noqa: E402
import l7_stavka as S  # noqa: E402


def _faily(tmp_path, popravki, vladelec=(("2021-12-20", 8.5), ("2022-02-28", 20.0)), vtoroj=(("2022-02-28", 20.0), ("2025-12-22", 16.0),
                                                                                              ("2026-02-16", 15.5))):
    """Три csv: ряд владельца, файл 2025–2026 (после ряда владельца; строка 16.02.2026 — позже границы), поправки первоисточника."""
    def zapis(imya, stroki, zag):
        p = tmp_path / imya
        p.write_text(zag + "\n" + "".join(",".join(map(str, s)) + "\n" for s in stroki), encoding="utf-8")
        return p
    return (zapis("v.csv", vladelec, "data_vstupleniya,stavka_pct"), zapis("b.csv", vtoroj, "data_vstupleniya,stavka_pct"),
            zapis("p.csv", [(d, v, "2022-02-11", "https://example/a ; https://example/b", "2026-12-04") for d, v in popravki],
                  "data_vstupleniya,stavka_pct,data_resheniya,source_url,accessed"))


def _sobrat(tmp_path, popravki):
    v, b, p = _faily(tmp_path, popravki)
    return S.sobrat(v, b, p)


def test_sobrat_popravka_dobavlyaetsya_a_sovpadayushchij_shag_net_i_pozdnij_shag_ne_vhodit(tmp_path):
    r = _sobrat(tmp_path, [("2022-02-14", 9.5), ("2022-02-28", 20.0)])
    assert r["data_vstupleniya"].dt.strftime("%Y-%m-%d").tolist() == ["2021-12-20", "2022-02-14", "2022-02-28", "2025-12-22"]
    assert r["stavka_pct"].tolist() == [8.5, 9.5, 20.0, 16.0] and r["data_vstupleniya"].max() <= G.LAST  # 16.02.2026 не вошла
    assert r["istochnik"].iloc[1].startswith("первоисточник cbr.ru, решение 2022-02-11: https://example/a")  # источник шага — в файле
    assert "ряд владельца" in r["istochnik"].iloc[0] and "файл 2025–2026" in r["istochnik"].iloc[3]
    assert S.tekst(r).splitlines()[2].startswith("2022-02-14,9.50,")


def test_sobrat_popravka_posle_granicy_ne_vhodit(tmp_path):
    r = _sobrat(tmp_path, [("2026-02-16", 15.5)])
    assert r["data_vstupleniya"].dt.strftime("%Y-%m-%d").tolist() == ["2021-12-20", "2022-02-28", "2025-12-22"]


def test_sobrat_protivorechie_znacheniya_na_odnoj_date_otkaz_a_ne_molchalivyj_vybor(tmp_path):
    with pytest.raises(G.Otkaz, match="противоречат"):
        _sobrat(tmp_path, [("2022-02-28", 21.0)])  # у владельца 20 % с 28.02.2022
    v, b, p = _faily(tmp_path, [], vtoroj=(("2022-02-28", 19.0), ("2025-12-22", 16.0)))  # файлы расходятся на общей дате
    with pytest.raises(G.Otkaz, match="расходятся"):
        S.sobrat(v, b, p)


def test_stavka_klyuchevaya_csv_na_diske_ravna_sborke_i_soderzhit_fevral_2022():
    assert G.F_STAVKA_OSN.read_text(encoding="utf-8") == S.tekst(S.sobrat())
    r = G.stavka_osnovnaya()
    assert r["2022-02-11"] == pytest.approx(0.085) and r["2022-02-14"] == pytest.approx(0.095)
    assert r["2022-02-25"] == pytest.approx(0.095) and r["2022-02-28"] == pytest.approx(0.20) and r.index.max() == G.LAST
    assert r["2025-12-22"] == pytest.approx(0.16) and r["2026-02-03"] == pytest.approx(0.16)  # шаг 16.02.2026 (15,5 %) не применён


def test_main_check_ne_pishet_i_otkaz_bez_faila_popravok(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "F_POPRAVKI", tmp_path / "net.csv")
    assert S.main(["--check"]) == 2 and "нет файла поправок" in capsys.readouterr().err
    monkeypatch.setattr(S, "F_STAVKA_OSN", tmp_path / "osn.csv")
    assert S.main(["--check", "--bez-popravok"]) == 1  # файла нет → расхождение, ничего не записано
    assert not (tmp_path / "osn.csv").exists()


def test_slit_klyuchi_strok_dvuh_ryadov_obyazany_sovpadat_i_dvojniki_stoyat_ryadom():
    m, b = {"sharpe": 1.3, "sharpe_trading": 2.0}, {"sharpe": 1.2, "sharpe_trading": 2.0}
    osn, dis = V.stroka("t", "P1", "S5", "sk", "", m, m), V.stroka("t", "P1", "S5", "sk", "", b, m)
    r = V.slit(osn, dis)
    k = list(r)
    assert r["sharpe_stavka"] == 1.3 and r["sharpe_stavka_ryad_dissertacii"] == 1.2 and k.index("sharpe_stavka_ryad_dissertacii") == k.index("sharpe_stavka") + 1
    with pytest.raises(ValueError, match="не совпали"):
        V.slit(osn, V.stroka("t", "P2", "S5", "sk", "", b, m))


def _pozicii():
    """AAA лонг все дни (доходность чередуется +1 % / −0,4 %), BBB без позиций; каждый календарный день (cal = 1)."""
    dt = pd.date_range("2025-12-24", "2026-01-30")
    g = np.where(np.arange(len(dt)) % 2 == 0, 0.01, -0.004)
    a = pd.DataFrame({"date": dt, "ticker": "AAA", "position": 1.0, "daily_gross_return": g})
    return pd.concat([a, a.assign(ticker="BBB", position=0.0, daily_gross_return=0.0)], ignore_index=True)


def test_sharpe_pri_dvuh_ryadah_izvestnyj_otvet_i_osnovnoj_ne_perepoln_s_dissertacii():
    """Равные веса, экспозиция e = 0,5, cal = 1: excess = r − e·ρ/365, std(total) = std(r) ⇒ Sharpe(ρ) = (mean(r) − e·ρ/365)·√252/std(r).
    Основной ряд 16 %, ряд диссертации 21 %: столбец без суффикса — 16 %, с суффиксом — 21 %; разность = e·0,05/365·√252/std(r)."""
    pos, konec = _pozicii(), pd.Timestamp("2026-01-30")
    idx = pd.date_range("2025-01-01", "2026-02-03")
    rf, rf2 = pd.Series(0.16, index=idx), pd.Series(0.21, index=idx)
    _, ew, row, _ = O.ocenit(pos, rf, "S6", konec, rf2)
    r, e = ew["portfolio_return"].values, ew["portfolio_exposure"].values
    assert np.allclose(e, 0.5) and (ew["cal_days"].values == 1).all()

    def formula(rho):
        return (r.mean() - 0.5 * rho / 365) * sqrt(252) / r.std(ddof=1)
    assert row["sharpe_ew"] == pytest.approx(formula(0.16), abs=1e-12) and row["sharpe_ew_ryad_dissertacii"] == pytest.approx(formula(0.21), abs=1e-12)
    razn = 0.5 * 0.05 / 365 * sqrt(252) / r.std(ddof=1)
    assert razn > 0 and row["sharpe_ew"] - row["sharpe_ew_ryad_dissertacii"] == pytest.approx(razn, abs=1e-12)  # ставка ниже → Шарп выше
    assert row["sharpe_pechat"] == pytest.approx(row["sharpe_ew"], abs=1e-12)  # у S6 схема печати = равные веса, при обоих рядах
    assert row["sharpe_pechat_ryad_dissertacii"] == pytest.approx(row["sharpe_ew_ryad_dissertacii"], abs=1e-12)
    _, _, bez, _ = O.ocenit(pos, rf, "S6", konec)  # ряда диссертации нет → двойник равен основному
    assert bez["sharpe_ew_ryad_dissertacii"] == bez["sharpe_ew"] == row["sharpe_ew"]


def test_tablicy_l7_dvojniki_po_godam_i_svod_na_diske():
    sv, pg = pd.read_csv(G.F_NAPECHATANO.parent / "tables/l7_svod.csv"), pd.read_csv(G.F_NAPECHATANO.parent / "tables/l7_po_godam.csv")
    for t, k in ((sv, "sharpe_ew"), (sv, "sharpe_pechat"), (pg, "sharpe_ew")):
        assert (t[k] != t[k + "_ryad_dissertacii"]).any() and t[[k, k + "_ryad_dissertacii"]].notna().all().all()
    r = sv[(sv["variant"] == "V0") & (sv["strategiya"] == "S5") & (sv["period"] == "P1")].iloc[0]
    assert r["sharpe_pechat_ryad_dissertacii"] == pytest.approx(1.27937, abs=1e-6)  # напечатанное 1,28 воспроизводится при ряде диссертации


def test_l6_svod_na_diske_pyat_pokazatelej_ne_zavisyat_ot_stavki_a_sharpe_dva_znacheniya_i_pometka():
    sv = pd.read_csv(G.F_NAPECHATANO.parent / "tables/l6_svod.csv")
    sh = sv["pokazatel"] == "sharpe_skhema_pechati"
    assert (sv.loc[~sh, "vosproizvedeno"] == sv.loc[~sh, "vosproizvedeno_ryad_dissertacii"]).all()  # не зависят от ставки
    assert (sv.loc[sh, "vosproizvedeno"] != sv.loc[sh, "vosproizvedeno_ryad_dissertacii"]).all()
    p1 = sv[sh & (sv["period"] == "P1")].set_index("strategiya")["vosproizvedeno_ryad_dissertacii"]
    assert p1["S5"] == pytest.approx(1.279370, abs=1e-6) and p1["S6"] == pytest.approx(2.057072, abs=1e-6)  # как напечатано (G2 L14)
    assert sv["resheno_vladelcem"].notna().sum() == 2  # S5, сделок в год, оба периода
    r = sv[sv["resheno_vladelcem"].notna()]
    assert set(r["pokazatel"]) == {"sdelok_v_god"} and set(r["strategiya"]) == {"S5"} and "печатать 0,74" in r.iloc[0]["resheno_vladelcem"]
