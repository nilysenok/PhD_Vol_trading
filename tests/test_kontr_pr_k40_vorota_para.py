"""K40: режим ворот для пары — запись в реестр просмотров ДО чтения, повтор без строк и побайтно, отказ, корреляция по определению, срез 2022–2025, `para` в N поправки."""
import numpy as np
import pandas as pd
import pytest

from kontr_pr_k40 import SLED, ZAKR, istochnik, katalog_par, rez_sint, stavka0, znach
from moex_volatility.kontr.pravila import paket_stavka as ps, para_smesh as pm, para_smesh_vorota as pv, vorota_ustoj as vu

POLYA = ["variant", "vid", "chto", "vremya", "sha_koda", "sha_dannyh"]


def kuhnya(tmp_path, sha="dd0"):
    zn = {(s, e): (znach(0.9, 1.5, 3.3, 71.8), znach(0.8, 1.6, 3.9, 70.0)) for s in ("osnovnoj", "2022_2025") for e in (ZAKR, SLED)}
    kat = katalog_par(tmp_path, {"A": ("10m", zn), "B": ("1d", zn)})
    (kat / "VOROTA_REESTR.csv").write_text(f"variant,vremya,sha_koda,sha_dannyh\nA,t,kk0,{sha}\nB,t,kk0,{sha}\n", encoding="utf-8")
    return dict(istochnik=istochnik(), varianty_dir=kat / "varianty", doc=kat, reestr=kat / "VOROTA_REESTR.csv", prosmotry=kat / "PROSMOTRY.csv",
                stavka_fn=stavka0, out=tmp_path / "out")


def schetchik(log, prosmotry, strok):
    """Первое же «чтение»: реестр просмотров обязан быть записан целиком. Ряды — по варианту (разные зёрна) на датах 2025–2026: срез 2022–2025 короче."""
    def schitat(v):
        if not log:
            assert prosmotry.exists(), "реестр просмотров не записан до чтения"
            assert len(pd.read_csv(prosmotry)) == strok
        log.append(v.id)
        return rez_sint(seed1=ord(v.id) + 1, seed2=ord(v.id) + 7, start="2025-11-03", T=70)
    return schitat


def zapustit(k, log, s1="A", s2="B", strok=2, **kw):
    return pv.zapusk(s1, s2, k["out"], istochnik=k["istochnik"], varianty_dir=k["varianty_dir"], doc=k["doc"], reestr=k["reestr"], prosmotry=k["prosmotry"],
                     schitat=schetchik(log, k["prosmotry"], strok), stavka_fn=k["stavka_fn"], **kw)


def test_reestr_do_chteniya_po_stroke_na_variant(tmp_path):
    k, log = kuhnya(tmp_path), []
    zapustit(k, log)
    pr = pd.read_csv(k["prosmotry"])
    assert list(pr.columns) == POLYA and pr["vid"].tolist() == ["para", "para"] and pr["variant"].tolist() == ["A", "B"]
    assert set(pr["chto"]) == {"S1_A+S2_B"} and log == ["A", "B"] and set(pr["sha_dannyh"]) == {"dd0"}


def test_para_iz_odnogo_varianta_odna_stroka(tmp_path):
    k, log = kuhnya(tmp_path), []
    zapustit(k, log, "A", "A", strok=1)
    assert len(pd.read_csv(k["prosmotry"])) == 1 and log == ["A"]


def test_mutant_reestr_posle_chteniya(tmp_path, monkeypatch):
    k = kuhnya(tmp_path)
    monkeypatch.setattr(vu, "zapisat_prosmotry", lambda *a, **kw: 0)              # запись «после»: до чтения её нет
    with pytest.raises(AssertionError, match="до чтения"):
        zapustit(k, [])


def test_povtor_bez_novyh_strok_pobajtno(tmp_path):
    k = kuhnya(tmp_path)
    zapustit(k, [])
    pr1, f1 = k["prosmotry"].read_bytes(), {p.name: p.read_bytes() for p in k["out"].iterdir()}
    zapustit(k, [])
    assert k["prosmotry"].read_bytes() == pr1 and f1 == {p.name: p.read_bytes() for p in k["out"].iterdir()} and set(f1) == {"PARA_A_B_korr_2226.csv"}


def test_otkaz_ne_otkrytyj_i_hesh(tmp_path):
    k = kuhnya(tmp_path)
    with pytest.raises(vu.Otkaz, match="не числится"):
        pv.zapusk("A", "Z", k["out"], istochnik=k["istochnik"], varianty_dir=k["varianty_dir"], doc=k["doc"], reestr=k["reestr"], prosmotry=k["prosmotry"],
                  schitat=lambda v: pytest.fail("чтение при отказе"), stavka_fn=stavka0)
    k["istochnik"].sha_dannyh = lambda: "другой"
    with pytest.raises(vu.Otkaz, match="хэш данных"):
        zapustit(k, [])
    assert not k["prosmotry"].exists() and not k["out"].exists()
    assert pv.main(["--s1", "../x", "--s2", "B", "--out", str(tmp_path)]) == 2


def test_korrelyaciya_po_opredeleniyu_i_srez_2022_2025(tmp_path):
    k, log = kuhnya(tmp_path), []
    kor = zapustit(k, log)
    ra, rb = rez_sint(seed1=ord("A") + 1, seed2=ord("A") + 7, start="2025-11-03", T=70), rez_sint(seed1=ord("B") + 1, seed2=ord("B") + 7, start="2025-11-03", T=70)
    x, y = ra[1].S1.port["trading_ret"], rb[0].S2.port["trading_ret"]                    # по карточкам: A внутридневной (след. бар), B дневной (закрытие t)
    po = [r for r in kor if r["rezhim"] == "po_karte"]
    assert [(r["srez"], r["isp_S1"], r["isp_S2"]) for r in po] == [("osnovnoj", SLED, ZAKR), ("2022_2025", SLED, ZAKR)]
    assert po[0]["korrelyaciya"] == pytest.approx(np.corrcoef(x, y)[0, 1]) and po[0]["dnej"] == 70
    kon = x.index <= pd.Timestamp("2025-12-31")
    assert 0 < kon.sum() < 70 and po[1]["dnej"] == int(kon.sum())                      # 2022–2025: ряды обрезаны по 31.12.2025
    assert po[1]["korrelyaciya"] == pytest.approx(np.corrcoef(x[kon], y[kon])[0, 1])
    assert [r for r in kor if r["rezhim"] == "oba_sled"][0]["isp_S2"] == SLED
    got = pm.korr_otkrytogo(k["out"], "A", "B", "po_karte", "osnovnoj")      # файл читается обратно сценарием пары
    assert got == pytest.approx(po[0]["korrelyaciya"])


def test_para_v_n_popravki(tmp_path):
    k = kuhnya(tmp_path)
    zapustit(k, [])
    assert "para" in ps.USTOJ_VIDY and ps.prosmotry(k["doc"], "A") == 1 and ps.chislo_para(k["doc"], "B") == 1
    pd.concat([pd.read_csv(k["prosmotry"]), pd.DataFrame([["A", "pereschet_stavki", "x", "t", "k", "d"]], columns=POLYA)]).to_csv(k["prosmotry"], index=False)
    assert ps.prosmotry(k["doc"], "A") == 1                                            # пересчёт ставки в N не входит
