"""K29, G7: отчёт (`otchet.py`) строится без правок формата для круга со сборками и для открытой сборки. Файлы — настоящий код: круг (`krug.schitat_kartochku`) и ворота
(`vorota.zapusk`) на синтетике во временных каталогах; новый файл `KRUG_N_sborka.csv` отчёту не мешает (читаются только прежние файлы)."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k29 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, otchet, variant
from test_kontr_pr_k29_vorota import VID, _zapusk, sreda            # noqa: F401  (fixture `sreda`: ворота на синтетике)


def _krug_so_sborkoj(var, out, karta=9):
    (var / f"KARTOCHKA_{karta}.json").write_text(json.dumps({"karta": karta, "varianty": ["d1", VID], "popytka_nachalo": 1, "opredelenie": "s_dividendami",
                                                           "shkala": "kalendarnaya"}), encoding="utf-8")
    krug.schitat_kartochku(karta, var, out, ist=K.ist_mira(bumagi=variant.BUMAGI), stavka_fn=S.stavka_const, log=lambda *a: None)


def _prochest(kat, krug_n=9):
    pd.DataFrame([{"variant": "d1", "semejstvo_otcheta": "indeks"}, {"variant": VID, "semejstvo_otcheta": "sborka"}]).to_csv(kat / "SEMEJSTVA_OTCHETA.csv", index=False)
    assert otchet.main(["--krug", str(krug_n), "--out", str(kat / "otchet"), "--vhod", str(kat)]) == 0
    return (kat / "otchet" / f"OTCHET_{krug_n}.md").read_text(encoding="utf-8"), pd.read_csv(kat / "otchet" / "SVOD_OTKRYTIJ.csv")


def test_otchet_stroitsya_dlya_kruga_so_sborkami_do_otkrytiya(sreda, tmp_path):
    kat = tmp_path / "kat"
    _krug_so_sborkoj(sreda["var"], kat)
    assert (kat / "KRUG_9_sborka.csv").exists()
    tekst, svod = _prochest(kat)
    assert "# Отчёт круга 9" in tekst and VID in tekst and "d1" in tekst and len(svod) == 0
    assert max(len(x) for x in tekst.splitlines()) < 400


def test_otchet_stroitsya_dlya_otkrytoj_sborki(sreda, tmp_path):
    kat = tmp_path / "kat"
    _krug_so_sborkoj(sreda["var"], kat)
    _zapusk(sreda)                                                                          # ворота на синтетике, один раз
    for p in sreda["out"].glob("VOROTA_*"):
        shutil.copy(p, kat / p.name)
    shutil.copy(sreda["reestr"], kat / "VOROTA_REESTR.csv")
    tekst, svod = _prochest(kat)
    assert VID in tekst and "открыт" in tekst and list(svod["variant"]) == [VID]
    assert (kat / "KRUG_9_sborka.csv").exists() and (kat / f"VOROTA_{VID}_sborka.csv").exists()
    blok = tekst[tekst.index(f"{VID}"):]
    assert "S1" in blok and "S2" in blok
    pd.DataFrame([{"variant": "d1", "semejstvo_otcheta": "indeks"}]).to_csv(kat / "SEMEJSTVA_OTCHETA.csv", index=False)
    with pytest.raises(ValueError, match=f"{VID} не найден"):       # открытой сборке нужна строка в SEMEJSTVA_OTCHETA.csv (семейство `sborka`) — прежнее правило K26
        otchet.main(["--krug", "9", "--out", str(kat / "otchet2"), "--vhod", str(kat)])
