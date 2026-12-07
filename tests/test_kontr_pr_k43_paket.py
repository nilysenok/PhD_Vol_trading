"""K43: предмет пакета (S1 / S2) по содержимому карточек, пакет AF05 (предмет — S2), пакеты I06 и AC01 побайтно прежние, N поправки — по источникам. Открытый период не читается."""
import json

import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED
from moex_volatility.kontr.pravila import paket, paket_stavka as ps, paket_tablicy as pt


# ---------- предмет пакета ----------
def _kat(tmp_path):
    """Синтетика: X (10m, раньше) и Y (10m, позже) с одинаковой S1; W (10m) с другой S1; D1 и D2 — дневные с одинаковой S1 (дубликат дневного предметом не делает)."""
    (tmp_path / "varianty").mkdir()
    s1 = lambda tf, z: {"tf_signala": tf, "razryv_otkr": {"sila": "z", "porog": z}}
    karty = {"X": s1("10m", 2.0), "Y": s1("10m", 2.0), "W": s1("10m", 3.0), "D1": s1("1d", 2.0), "D2": s1("1d", 2.0)}
    for i, (v, s) in enumerate(karty.items()):
        (tmp_path / "varianty" / f"{v}.json").write_text(json.dumps({"id": v, "den": "osnovnaya", "S1": s, "S2": {}}), encoding="utf-8")
    pd.DataFrame({"variant": list(karty), "vremya": [f"2026-12-07T10:0{i}:00" for i in (1, 2, 3, 4, 5)], "krug_razrabotki": 1}).to_csv(tmp_path / "SVOD_OTKRYTIJ.csv", index=False)
    return tmp_path


def proverit_predmet(kat, fn):
    assert [fn(kat, v) for v in ("X", "Y", "W", "D1", "D2")] == ["S1", "S2", "S1", "S1", "S1"]


def test_predmet_po_soderzhaniyu_kartochek(tmp_path):
    proverit_predmet(_kat(tmp_path), pt.predmet)


def test_mutant_predmet_po_imeni(tmp_path):
    with pytest.raises(AssertionError):
        proverit_predmet(_kat(tmp_path), lambda kat, v: "S2" if v == "AF05" else "S1")


def test_mutant_predmet_bez_poryadka_otkrytiya(tmp_path):
    def vse(kat, v):                                       # сравнение с любым другим вариантом, а не только с более ранним: X тоже «двойник»
        j = json.loads((kat / "varianty" / f"{v}.json").read_text(encoding="utf-8"))
        ost = [json.loads(p.read_text(encoding="utf-8")) for p in (kat / "varianty").glob("*.json") if p.stem != v]
        return "S2" if j["S1"]["tf_signala"] == "10m" and any(k["S1"] == j["S1"] for k in ost) else "S1"
    with pytest.raises(AssertionError):
        proverit_predmet(_kat(tmp_path), vse)


def test_predmet_nastoyashchih_variantov():
    assert {v: pt.predmet(PRAVILA, v) for v in ("AF05", "AC01", "AD06", "AD05", "I06")} == {"AF05": "S2", "AC01": "S1", "AD06": "S1", "AD05": "S1", "I06": "S1"}


# ---------- пакет AF05 (предмет — S2) ----------
def _postroit(tmp_path, vid, papka):
    d = tmp_path / papka
    d.mkdir()
    paket.postroit(PRAVILA, d, vid)
    return d


def test_paket_af05_predmet_s2_shirina_i_povtor(tmp_path):
    a, b = _postroit(tmp_path, "AF05", "a"), _postroit(tmp_path, "AF05", "b")
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()} and len(list(a.iterdir())) == 15
    md = (a / "PAKET_AF05.md").read_text(encoding="utf-8")
    assert "Предмет пакета — S2" in md and "### 5б. Сдвиг параметров (предмет — S2)" in md and "Сдвигов на один шаг (S2): 8." in md
    assert "Сдвигов, изменивших S1: 0 из 8" in md and "Основное исполнение — следующий бар" in md
    sd = pd.read_csv(a / "PAKET_AF05_5b_sdvig.csv")
    assert len(sd) == 8 * 2 + 4 * 2 and set(sd.parametr.str.extract(r"\((.*)\)")[0]) == {"porog@S2", "okno@S2", "cel@S2", "maks_sig@S2"}
    z = sd[(sd.ispolnenie == SLED) & (sd.bazovoe == 0)]
    assert len(z) == 8 and (z.b_vypolneno == z.b_S2).all()                                         # итог — по S2


def test_paket_af05_vklyuchaet_s1_pokazannuyu(tmp_path):
    a = _postroit(tmp_path, "AF05", "a")
    t = pd.read_csv(a / "PAKET_AF05_1_pokazateli.csv").set_index(["strategiya", "pokazatel"])
    x = pd.read_csv(PRAVILA / "VOROTA_AF05.csv").query("srez == 'osnovnoj' and ispolnenie == 'otkrytie_t1'").iloc[0]
    assert t.loc[("S2", "sharpe_izbytochnyj"), "osnovnoj"] == pytest.approx(x["S2_sharpe_izbytochnyj"])
    assert t.loc[("S1", "sharpe_izbytochnyj"), "osnovnoj"] == pytest.approx(x["S1_sharpe_izbytochnyj"])


def test_mutant_paket_af05_predmet_s1(monkeypatch, tmp_path):
    monkeypatch.setattr(pt, "predmet", lambda kat, vid: "S1")
    a = _postroit(tmp_path, "AF05", "a")
    with pytest.raises(AssertionError):
        assert "Предмет пакета — S2" in (a / "PAKET_AF05.md").read_text(encoding="utf-8")


def test_paket_i06_i_ac01_ravny_fajlam(tmp_path):
    for vid in ("I06", "AC01"):
        d = _postroit(tmp_path, vid, vid)
        fajly = sorted(p.name for p in d.iterdir())
        assert len(fajly) == 15
        for f in fajly:
            assert (d / f).read_bytes() == (PRAVILA / f).read_bytes(), f


# ---------- N поправки AF05 и AC01 — по источникам ----------
@pytest.mark.parametrize("vid, do", (("AF05", 28), ("AC01", 25)))
def test_n_popravki_po_istochnikam(tmp_path, vid, do):
    d = _postroit(tmp_path, vid, "a")
    t = pd.read_csv(d / f"PAKET_{vid}_7b_popravka.csv")
    pr = pd.read_csv(PRAVILA / "PROSMOTRY.csv")
    chteniya = int(((pr["variant"] == vid) & pr["vid"].isin(["bez_bumagi", "sdvig", "butstrap", "para"])).sum())
    otk = len(ps.otkrytye(PRAVILA, do))
    assert set(t.n_prosmotrov) == {chteniya} and set(t.n_otkrytij) == {otk} and set(t.n_popravki) == {otk + chteniya}
    assert int(((pr["variant"] == vid) & (pr["vid"] == "para")).sum()) >= 1                      # просмотр пары входит в N обоих вариантов пары (K-034)
