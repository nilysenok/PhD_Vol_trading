"""K54b: сценарии `krug` (карточка из двух временных JSON) и `vorota` на синтетике проходят сквозь блоки `polosa_chas`, `polosa_den` и дают числа прямого счёта; перечни блоков (`svod_semejstv`, `maks_pozicij`,
`vorota_ustoj.svyazi`, `ves`) знают новые блоки. Источник — случайное блуждание (`kontr_pr_k54b.bary55`), сети и настоящих данных нет."""
import dataclasses
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k54 as T
import kontr_pr_k54b as B
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, maks_pozicij, pokazateli_schet as ps, svod_semejstv, variant, vorota, vorota_ustoj

IMENA = ("polosa_chas", "polosa_den")
VID = {"polosa_chas": "kb1", "polosa_den": "kb2"}


@pytest.fixture(scope="module")
def ist_razr():
    return B.ist55("2015-01-05", 160)


def test_krug_karta_iz_dvuh_vremennyh_json_prohodit_cherez_oba_bloka(tmp_path, ist_razr):
    var = tmp_path / "var"
    var.mkdir()
    for i in IMENA:
        (var / f"{VID[i]}.json").write_text(json.dumps(B.json_varianta(i, VID[i])), encoding="utf-8")
    (var / "KARTOCHKA_0.json").write_text(json.dumps({"karta": 0, "varianty": [VID[i] for i in IMENA], "popytka_nachalo": 1}), encoding="utf-8")
    itog = krug.schitat_kartochku(0, var, tmp_path / "out", ist=ist_razr, stavka_fn=S.stavka_const, log=lambda *_: None)
    t = pd.read_csv(tmp_path / "out" / "KRUG_0.csv")
    assert list(t["variant"]) == [VID["polosa_chas"]] * 2 + [VID["polosa_den"]] * 2
    for v, rez in itog:
        pryamo = ps.schitat_variant(ist_razr, variant.zagruzit(var / f"{v.id}.json"), ps.RAZRABOTKA, S.stavka_const, es=(0, 1))
        for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
            r = t[(t["variant"] == v.id) & (t["ispolnenie"] == isp)].iloc[0]
            for sid in ("S1", "S2"):
                n = len(getattr(pryamo[e], sid).sdelki)
                assert r[f"sdelok_vsego_{sid}"] == n == len(getattr(rez[e], sid).sdelki) > 3, (v.id, sid, e)


@pytest.mark.parametrize("imya", IMENA)
def test_vorota_na_sinteticheskih_dannyh_ne_padayut_na_novom_bloke(tmp_path, imya):
    bary = {t: B.bary55(i, "2021-12-01", 120) for i, t in enumerate(variant.BUMAGI)}
    ind = B.bary55(99, "2021-12-01", 120, 0.002)
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID[imya]}.json").write_text(json.dumps(B.json_varianta(imya, VID[imya])), encoding="utf-8")
    istochnik = SimpleNamespace(vydat_token=lambda vid, zamok=None: "tok", TOKEN_ENV="KONTR_K54B_PROBA", zagruzit=lambda tf, chast: bary,
                                zagruzit_indeks=lambda tf, chast: ind, verify_put=lambda vid: None, sha_koda=lambda: "", sha_dannyh=lambda: "")
    rez = vorota.zapusk(VID[imya], tmp_path / "out", istochnik=istochnik, varianty_dir=var, stavka_fn=S.stavka_const, sobytiya_tablica={})
    assert set(rez) == {0, 1}
    v = variant.zagruzit(var / f"{VID[imya]}.json")
    ist = krug.istochnik(lambda tf: bary, lambda tf: ind, sobytiya_tablica={})
    pryamo = ps.schitat_variant(ist, dataclasses.replace(v, dividendy=True), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    t = pd.read_csv(tmp_path / "out" / f"VOROTA_{VID[imya]}.csv")
    t = t[t["srez"] == "osnovnoj"]
    for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
        r = t[t["ispolnenie"] == isp].iloc[0]
        for sid in ("S1", "S2"):
            assert r[f"sdelok_vsego_{sid}"] == len(getattr(pryamo[e], sid).sdelki) > 3


@pytest.mark.parametrize("imya", IMENA)
def test_perechni_blokov_znayut_novye_bloki(imya):
    sem = svod_semejstv.semejstvo({"S1": {imya: {}}, "S2": {}})
    assert sem == imya and imya in svod_semejstv.NAZVANIYA
    p = getattr(B.var_den() if imya == "polosa_den" else B.var_chas(), "S1")
    plohoj = dataclasses.replace(p, maks_pozicij=3)
    msgs = []
    maks_pozicij.proverit(plohoj, "S1", lambda ok, m: msgs.append(m) if not ok else None)
    assert any(imya in m for m in msgs)                                          # `maks_pozicij` только у дневных вариантов: с новым блоком — ошибка загрузки
    p3 = getattr(T.variant_(imya, T.blok_den(maks=3) if imya == "polosa_den" else T.blok_chas(maks=3)), "S2")
    assert (imya, False) not in vorota_ustoj.svyazi(p3) and (f"{imya}.maks_signalov", False) in vorota_ustoj.svyazi(p3)
