"""K61b: необязательный ключ члена сборки `ispolnenie` (`zakrytie_t` | `otkrytie_t1` | null). Синтетический мир `kontr_pr_k29`.
Член с ключом считается при своём исполнении в ОБОИХ столбцах сборки; без ключа — при исполнении сборки `e`, как прежде; без ключа хэш прежний."""
import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
from kontr_pr_k29 import chlen, karta, napisat, sborka
from test_kontr_pr_k29_summa import _summa
from moex_volatility.kontr.pravila import krug, sborka_schet, sborka_zagruzka as sz, variant

ZAKR, SLED = "zakrytie_t", "otkrytie_t1"
E_ISP = {ZAKR: 0, SLED: 1}


def chl(v, strategiya, ves, isp=None):
    return {**chlen(v, strategiya, ves), **({"ispolnenie": isp} if isp is not False else {})} if isp else chlen(v, strategiya, ves)


def postroit(tmp_path, isp_r=SLED, isp_d=ZAKR, w=0.5):
    """Сборка: r1 (роль AR01: зависит от исполнения) вес 1 + d1 (роль I06) вес w; ключи членов — isp_r, isp_d."""
    var = napisat(tmp_path / "var", karta("r1"), karta("d1"),
                  sborka("sb", [chl("r1", "S1", 1.0, isp_r), chl("d1", "S1", w, isp_d)], [chl("r1", "S2", 1.0, isp_r), chl("d1", "S2", w, isp_d)]))
    return sz.zagruzit(var / "sb.json")


@pytest.fixture(scope="module")
def mir():
    return K.ist_mira()


def summa_po_ispolneniyam(mir, spisok, ei):
    """{тикер: DataFrame} суммы: каждый член считается отдельно кодом K29 при своём e, веса и объединение дней — руками."""
    chl = [_summa(mir, [c], ec, True) for c, ec in zip(spisok, ei)]       # `_summa` из одного члена уже умножает на его вес
    out = {}
    for t in K.BUM3:
        dni = sorted(set().union(*[set(x[t].index) for x in chl]))
        z = pd.DataFrame(0.0, index=dni, columns=["net", "kom", "gro", "znak", "abs", "abs_znak"])
        for x in chl:
            y = x[t].reindex(dni).fillna(0.0)
            for k in ("net", "kom", "gro", "znak", "abs", "abs_znak"):
                z[k] += y[k]
        z["poz"] = z["abs"] - (z["abs_znak"] - z["znak"].abs())
        out[t] = z
    return out


def proverka_summy(mir, sb):
    """Сумма рядов = Σ ves · ряд члена при его исполнении (у члена без ключа — при e сборки); оба столбца сборки считаются заново."""
    rez = K.schitat(mir, sb, True)
    for e in K.ES:
        for sid, spisok in (("S1", sb.S1), ("S2", sb.S2)):
            ei = [E_ISP[c.ispolnenie] if c.ispolnenie else e for c in spisok]
            rs = getattr(rez[e], sid)
            ref = summa_po_ispolneniyam(mir, spisok, ei)
            for t in K.BUM3:
                assert len(rs.ryady[t]["dni"]) == len(ref[t])
                for k in ("net", "kom", "gro", "poz"):
                    assert np.allclose(rs.ryady[t][k], ref[t][k].values, rtol=1e-12, atol=1e-15), (sid, t, e, k)
    return rez


def test_ryady_chlenov_zavisyat_ot_ispolneniya_kontrol(tmp_path, mir):
    """Контроль нетривиальности: у r1 ряды при e = 0 и e = 1 различны (иначе мутанты не ловились бы)."""
    sb = postroit(tmp_path)
    c = sb.S1[0]
    a, b = (_summa(mir, [c], e, True) for e in K.ES)
    assert any(not np.allclose(a[t]["net"].values, b[t]["net"].values) for t in K.BUM3)


def test_summa_ryadov_pri_ispolnenii_chlenov_i_stolbcy_ravny(tmp_path, mir):
    sb = postroit(tmp_path)
    assert [c.ispolnenie for c in sb.S1] == [SLED, ZAKR]
    rez = proverka_summy(mir, sb)
    for sid in ("S1", "S2"):
        a, b = getattr(rez[0], sid), getattr(rez[1], sid)
        for t in K.BUM3:
            for k in ("net", "kom", "gro", "poz"):
                assert np.allclose(a.ryady[t][k], b.ryady[t][k], rtol=1e-12, atol=1e-15)       # оба столбца равны между собой
        assert np.allclose(a.port["trading_ret"].values, b.port["trading_ret"].values, rtol=1e-12, atol=1e-15)


def test_chlen_bez_klyucha_pri_ispolnenii_sborki(tmp_path, mir):
    """Один член с ключом, другой без: без ключа — при e сборки (столбцы различны), с ключом — при своём."""
    sb = postroit(tmp_path, isp_r=None, isp_d=ZAKR)
    rez = proverka_summy(mir, sb)
    assert any(not np.allclose(rez[0].S1.ryady[t]["net"], rez[1].S1.ryady[t]["net"]) for t in K.BUM3)


def test_sborka_bez_klyuchej_schitaetsya_kak_prezhde(tmp_path, mir):
    sb = postroit(tmp_path, None, None)
    assert all(c.ispolnenie is None for c in sb.S1 + sb.S2)
    proverka_summy(mir, sb)


def test_znacheniya_klyucha_v_heshe_null_net(tmp_path):
    def h(isp_r, isp_d):
        return sz.hesh(postroit(tmp_path / f"{isp_r}{isp_d}", isp_r, isp_d))
    bez = h(None, None)
    assert bez == hashlib.sha256(json.dumps({"id": "sb", "sborka": {s: [{"variant": c.variant.id, "strategiya": c.strategiya, "ves": c.ves, "hesh": variant.hesh(c.variant)}
                                                                         for c in getattr(postroit(tmp_path / "x", None, None), s)] for s in ("S1", "S2")}},
                                            sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()      # формула хэша без ключа — прежняя
    xs = {h(a, b) for a in (None, ZAKR, SLED) for b in (None, ZAKR, SLED)}
    assert len(xs) == 9                                                    # все девять сочетаний различны


def test_null_klyucha_ravno_otsutstviyu(tmp_path):
    d = sborka("sb", [chlen("r1", "S1", 1.0)], [chlen("r1", "S2", 1.0)])
    var = napisat(tmp_path / "var", karta("r1"), d)
    h0 = sz.hesh(sz.zagruzit(var / "sb.json"))
    for s in ("S1", "S2"):
        d["sborka"][s][0]["ispolnenie"] = None
    napisat(tmp_path / "var", d)
    sb = sz.zagruzit(var / "sb.json")
    assert sb.S1[0].ispolnenie is None and sz.hesh(sb) == h0


@pytest.mark.parametrize("zn", ["zakrytie", "ZAKRYTIE_T", "", 0, 1, True, ["zakrytie_t"], {"a": 1}, 1.5])
def test_inoe_znachenie_klyucha_oshibka_zagruzki(tmp_path, zn):
    d = sborka("sb", [{**chlen("r1", "S1", 1.0), "ispolnenie": zn}], [chlen("r1", "S2", 1.0)])
    var = napisat(tmp_path / "var", karta("r1"))
    with pytest.raises(variant.VariantOshibka, match="ispolnenie"):
        sz.iz_slovarya(d, var)


def test_lishnij_klyuch_chlena_po_prezhnemu_oshibka(tmp_path):
    d = sborka("sb", [{**chlen("r1", "S1", 1.0), "ispolneniye": SLED}], [chlen("r1", "S2", 1.0)])
    var = napisat(tmp_path / "var", karta("r1"))
    with pytest.raises(variant.VariantOshibka):
        sz.iz_slovarya(d, var)


def test_heshi_W01_W04_prezhnie():
    """Карточки W01–W04 без ключа: хэш сборки равен формуле без ключа (члены читаются без `ispolnenie`)."""
    for vid in ("W01", "W02", "W03", "W04"):
        sb = sz.zagruzit(krug.VARIANTY / f"{vid}.json")
        assert all(c.ispolnenie is None for c in sb.S1 + sb.S2)
        d = {"id": vid, "sborka": {s: [{"variant": c.variant.id, "strategiya": c.strategiya, "ves": c.ves, "hesh": variant.hesh(c.variant)} for c in getattr(sb, s)]
                                   for s in ("S1", "S2")}}
        if sb.dividendy:
            d["dividendy"] = True
        assert sz.hesh(sb) == hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# --- мутанты: проверка суммы обязана падать ---

def _podmena(monkeypatch, fn):
    orig = sborka_schet._bary_chlena
    monkeypatch.setattr(sborka_schet, "_bary_chlena", lambda ist, c, *a: fn(orig, ist, c, *a))


def test_myutant_klyuch_ne_dejstvuet(tmp_path, mir, monkeypatch):
    sb = postroit(tmp_path)
    _podmena(monkeypatch, lambda orig, ist, c, *a: orig(ist, replace(c, ispolnenie=None), *a))
    with pytest.raises(AssertionError):
        proverka_summy(mir, sb)


def test_myutant_klyuch_tolko_v_odnom_stolbce(tmp_path, mir, monkeypatch):
    sb = postroit(tmp_path)

    def fn(orig, ist, c, *a):
        x, y = orig(ist, c, *a), orig(ist, replace(c, ispolnenie=None), *a)
        return {e: (x if e == 0 else y)[e] for e in x}
    _podmena(monkeypatch, fn)
    with pytest.raises(AssertionError):
        proverka_summy(mir, sb)


def test_myutant_ispolneniya_pereputany(tmp_path, mir, monkeypatch):
    sb = postroit(tmp_path)
    obr = {ZAKR: SLED, SLED: ZAKR}
    _podmena(monkeypatch, lambda orig, ist, c, *a: orig(ist, replace(c, ispolnenie=obr.get(c.ispolnenie)), *a))
    with pytest.raises(AssertionError):
        proverka_summy(mir, sb)


def test_myutant_stolbec_sborki_ne_ravnen_mezhdu_soboj(tmp_path, mir, monkeypatch):
    """Мутант «ключ действует только у члена S1»: у S2 ключ молча теряется — сумма S2 не сходится."""
    sb = postroit(tmp_path)
    _podmena(monkeypatch, lambda orig, ist, c, sid, *a: orig(ist, c if sid == "S1" else replace(c, ispolnenie=None), sid, *a))
    with pytest.raises(AssertionError):
        proverka_summy(mir, sb)
