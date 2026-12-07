"""K30, G6: сценарий ворот (`vorota.zapusk`) на синтетике (бары в памяти, подменный источник без файлов ворот и реестра) с `razryv_otkr.sila = polosa_razryva` у S2 даёт те же числа, что прямой расчёт
`schitat_variant`; при параметре `bez_luchshih_dnej` (командная строка `--bez-luchshih N`) — ещё `VOROTA_<id>_bez_luchshih.csv` (срез × определение × исполнение × стратегия), по умолчанию файла нет,
неверное N — ошибка до выдачи токена. Настоящие данные ворот не читаются, настоящий реестр не трогается."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import bez_luchshih as bl, pokazateli_schet as ps, srezy, variant, vorota
from test_kontr_pr_k28_vorota import BARY, IND, ist_pryamoj, sobytiya
from test_kontr_pr_k30_bez_luchshih import KART, VID


def istochnik(vydano):
    def token(vid, zamok=None):
        vydano.append(vid)
        return "tok"
    return SimpleNamespace(vydat_token=token, TOKEN_ENV="KONTR_K30_PROBA", zagruzit=lambda tf, chast: BARY, zagruzit_indeks=lambda tf, chast: IND,
                           verify_put=lambda vid: None, sha_koda=lambda: "", sha_dannyh=lambda: "")


def otkryt(tmp_path, imya, **kw):
    var = tmp_path / imya / "var"
    var.mkdir(parents=True)
    (var / f"{VID}.json").write_text(json.dumps(KART), encoding="utf-8")
    vydano = []
    out = tmp_path / imya / "out"
    rez = vorota.zapusk(VID, out, istochnik=istochnik(vydano), varianty_dir=var, stavka_fn=S.stavka_const, sobytiya_tablica=sobytiya(), **kw)
    return var, out, rez, vydano


def test_vorota_s_polosoj_razryva_i_tablicej_bez_luchshih(tmp_path):
    var, out, rez, _ = otkryt(tmp_path, "s", bez_luchshih_dnej=3)
    v = variant.zagruzit(var / f"{VID}.json")
    assert v.S2.razryv_otkr.sila == "polosa_razryva"
    t = pd.read_csv(out / f"VOROTA_{VID}_bez_luchshih.csv", dtype={"daty": str})
    assert list(t.columns) == bl.KOLONKI_VOROT and len(t) == 3 * 2 * 2 * 2 and set(t["srez"]) == set(srezy.SREZY)
    for suf, div, opr in (("", True, "s_dividendami"), ("_bezdiv", False, "bez_dividendov")):
        pryamo = ps.schitat_variant(ist_pryamoj(), dataclasses.replace(v, dividendy=div), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        osn = pd.read_csv(out / f"VOROTA_{VID}{suf}.csv")
        for imya in srezy.SREZY:
            for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
                glavnaya = osn[(osn["srez"] == imya) & (osn["ispolnenie"] == isp)].iloc[0]
                for sid in ("S1", "S2"):
                    r = t[(t["srez"] == imya) & (t["opredelenie"] == opr) & (t["ispolnenie"] == isp) & (t["strategiya"] == sid)].iloc[0]
                    assert r["sharpe"] == pytest.approx(glavnaya[f"{sid}_sharpe_izbytochnyj"], rel=1e-8)
                    assert len(r["daty"].split(";")) == 3
                    if imya == srezy.OSNOVNOJ:
                        sh, sb, dl, dt = bl.bez_luchshih(getattr(pryamo[e], sid).port, 3, pryamo[e].let)
                        assert (r["sharpe"], r["sharpe_bez"]) == (pytest.approx(sh), pytest.approx(sb)) and r["daty"].split(";") == dt
        assert (osn[osn["srez"] == "osnovnoj"]["sdelok_vsego_S2"] > 5).all()                 # S2 `polosa_razryva` торгует на синтетике


def test_bez_parametra_fajla_net_a_ostalnye_fajly_te_zhe(tmp_path):
    _, out, _, _ = otkryt(tmp_path, "s", bez_luchshih_dnej=3)
    _, bez, _, _ = otkryt(tmp_path, "b")
    assert not (bez / f"VOROTA_{VID}_bez_luchshih.csv").exists()
    assert sorted(p.name for p in out.iterdir()) == sorted([p.name for p in bez.iterdir()] + [f"VOROTA_{VID}_bez_luchshih.csv"])
    for p in bez.iterdir():
        assert (out / p.name).read_bytes() == p.read_bytes(), p.name


@pytest.mark.parametrize("n", [0, -1, True, 2.5])
def test_oshibka_chisla_do_vydachi_tokena(tmp_path, n):
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps(KART), encoding="utf-8")
    vydano = []
    with pytest.raises(ValueError, match="bez_luchshih_dnej"):
        vorota.zapusk(VID, tmp_path / "o", istochnik=istochnik(vydano), varianty_dir=var, stavka_fn=S.stavka_const, bez_luchshih_dnej=n)
    assert vydano == [] and not (tmp_path / "o").exists()


def test_komandnaya_stroka_peredaet_n(monkeypatch):
    vyzovy = []
    monkeypatch.setattr(vorota, "zapusk", lambda *a, **kw: vyzovy.append(kw))
    assert vorota.main(["--variant", "X", "--out", "o", "--bez-luchshih", "3"]) == 0
    assert vorota.main(["--variant", "X", "--out", "o"]) == 0
    assert [k["bez_luchshih_dnej"] for k in vyzovy] == [3, None]
