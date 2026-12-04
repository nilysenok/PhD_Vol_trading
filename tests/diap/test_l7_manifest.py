"""L7: сверка с манифестом (хэши файлов позиций и параметров), режим --check, отказ по ставке — на копии выхода
в tmp_path; репозиторий не меняется. Нужны готовые `vyhod/l7` и `tables/l7_*.csv` (полный прогон)."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l3_proverka as pr  # noqa: E402
import l7_otbory as M  # noqa: E402
import l7_stavka as S  # noqa: E402

VYHOD = pr.ROOT / "docs/plany/diap/vyhod/l7"
TABL = ["l7_svod.csv", "l7_po_godam.csv", "l7_po_tikeram.csv", "l7_parametry_sravnenie.csv"]
pytestmark = pytest.mark.skipif(not (VYHOD / "manifest.json").exists()
                                or not all((M.TABLICY / t).exists() for t in TABL), reason="нет выхода L7")


@pytest.fixture
def kopiya(tmp_path):
    shutil.copytree(VYHOD, tmp_path / "vyhod")
    (tmp_path / "tabl").mkdir()
    for t in TABL:
        shutil.copy(M.TABLICY / t, tmp_path / "tabl" / t)
    return tmp_path / "vyhod", tmp_path / "tabl"


def _args(vyhod, tabl, *dop):
    return ["--vyhod", str(vyhod), "--tablicy", str(tabl), "--bez-rascheta", *dop]


def test_l7_sravnit_hashi_vidit_otlichie_i_vlozhennyj_slovar():
    tek = {"a": "1", "kod_sha256": {"x": "1", "y": "2"}}
    assert M.sravnit_hashi(tek, tek) == []
    assert M.sravnit_hashi({"a": "1", "kod_sha256": {"x": "1", "y": "9"}}, tek) == ["kod_sha256/y"]
    assert M.sravnit_hashi({"kod_sha256": {"x": "1", "y": "2"}}, tek) == ["a"]  # нет ключа в манифесте — расхождение


def test_l7_podmena_pozicij_V1_otkaz_po_hashu_kod_2(kopiya, capsys):
    vyhod, tabl = kopiya
    f = vyhod / "pozicii_A_varianty.parquet"
    p = pd.read_parquet(f)
    p.loc[p["variant"] == "V1", "position"] = 0.0  # обнулённые позиции V1
    p.to_parquet(f, index=False)
    assert M.main(_args(vyhod, tabl, "--sverka")) == 2
    assert "pozicii_sha256" in capsys.readouterr().err


def test_l7_podmena_parametrov_otkaz_po_hashu_kod_2(kopiya, capsys):
    vyhod, tabl = kopiya
    f = vyhod / "parametry_A_varianty.csv"
    f.write_text(f.read_text().replace("ok", "net_vybora", 1))
    assert M.main(_args(vyhod, tabl)) == 2
    assert "parametry_sha256" in capsys.readouterr().err


def test_l7_check_chistyj_vyhod_OK_i_nichego_ne_pishet(kopiya, capsys):
    vyhod, tabl = kopiya
    do = {f.name: f.read_bytes() for f in [*tabl.iterdir(), vyhod / "manifest.json"]}
    assert M.main(_args(vyhod, tabl, "--check", "--sverka", "--proverka-svoda")) == 0
    assert capsys.readouterr().out.rstrip().endswith("OK")
    assert do == {f.name: f.read_bytes() for f in [*tabl.iterdir(), vyhod / "manifest.json"]}


def test_l7_check_isporchennaya_yachejka_ne_OK_kod_1(kopiya, capsys):
    vyhod, tabl = kopiya
    f = tabl / "l7_svod.csv"
    isporcheno = f.read_text().replace("1.2169", "1.2170", 1)
    assert isporcheno != f.read_text()
    f.write_text(isporcheno)
    assert M.main(_args(vyhod, tabl, "--check")) == 1
    vyvod = capsys.readouterr().out
    assert "РАСХОЖДЕНИЕ" in vyvod and "l7_svod.csv" in vyvod
    assert f.read_text() == isporcheno  # --check таблицы не перезаписывает


def test_l7_check_podmena_koda_ocenki_v_manifeste_vidna(kopiya, capsys):
    vyhod, tabl = kopiya
    m = json.loads((vyhod / "manifest.json").read_text())
    m["ocenka"]["kod_ocenki_sha256"]["scripts/diap/l7_ocenka.py"] = "0" * 64
    (vyhod / "manifest.json").write_text(json.dumps(m))
    assert M.main(_args(vyhod, tabl, "--check")) == 1
    assert "l7_ocenka.py" in capsys.readouterr().out


def test_l7_stavka_proekta_ne_pokryvaet_2022_2024_otkaz_kod_2(kopiya, capsys):
    vyhod, tabl = kopiya
    do = {f.name: f.read_bytes() for f in [*tabl.iterdir(), vyhod / "manifest.json"]}
    assert M.main(_args(vyhod, tabl, "--stavka", str(S.STAVKA_HVOST))) == 2
    assert "не покрывает" in capsys.readouterr().err
    assert do == {f.name: f.read_bytes() for f in [*tabl.iterdir(), vyhod / "manifest.json"]}  # отказ ничего не писал


def test_l7_obychnyj_zapusk_pishet_tablicy_i_obnovlyaet_ocenku(kopiya):
    vyhod, tabl = kopiya
    (tabl / "l7_svod.csv").write_text("x\n")
    m = json.loads((vyhod / "manifest.json").read_text())
    m.pop("ocenka", None)
    (vyhod / "manifest.json").write_text(json.dumps(m))
    assert M.main(_args(vyhod, tabl, "--sverka")) == 0
    assert (tabl / "l7_svod.csv").read_text().startswith("variant,strategiya,period")
    assert set(json.loads((vyhod / "manifest.json").read_text())["ocenka"]) >= {"kod_ocenki_sha256", "stavka_p1_sha256"}
    assert M.main(_args(vyhod, tabl, "--check")) == 0
