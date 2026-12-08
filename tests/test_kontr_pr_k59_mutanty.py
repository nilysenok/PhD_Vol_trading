"""K59, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`; функции мутанта подставляются в настоящий модуль через `monkeypatch`) должна ломать известный ответ;
на настоящем коде ответ верен. `ves.tormoz` — «>» вместо «≥», ряд без тормоза, день D в П, ряд с начала данных, базовый вес `posle` потерян; `otrasl_odin` — сама бумага сосед, любой знак, режим перепутан, чужие группы;
`vchera_obem` — день D−1 в медиане, объём дня D, строгие границы. Источник строится заново на каждый прогон."""
import pytest

import kontr_pr_k25 as K25
import kontr_pr_k56 as H56
import kontr_pr_k59 as H
import test_kontr_pr_k59_otrasl as TO
import test_kontr_pr_k59_tormoz as TT
import test_kontr_pr_k59_obem as TV
from moex_volatility.kontr.pravila import otrasl_odin, vchera_obem, ves_dnya, ves_tormoz

# ---- ves.tormoz -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
PLAN_PER = ["L", "L", None, "L", "L", "W", "L", "L", "W", "L"]
PLAN_PL = ["L", "L", "L", "W", "L", "L"]
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}


def sc_tormoz(e=0):
    """Веса четырёх сценариев: порог на выбранном плане, граница «≥» (17 бумаг), период с индекса 2, тормоз вместе с `posle`."""
    dni = H56.seriya(H.plan_n(TT.PLAN))
    a = H.vesa(H.baru(dni, TT.p_t(0.2, 0.25), es=(e,)), e, "AFLT")
    b = H.vesa(H.baru(H56.seriya({t: ["L"] * 5 for t in H.BUMAGI}), H56.p_ves(H.ves_t(0.390625, 0.5), maks_signalov=17), es=(e,)), e, "AFLT")
    dp = H56.seriya(H.plan_n(PLAN_PER))
    c = TT.vesa_perioda(dp, TT.p_t(0.15, 0.5), TT.K.daty(len(dp["AFLT"]))[H.D0 + 2], e)
    dl = H56.seriya(H.plan_n(PLAN_PL))
    d = H.vesa(H.baru(dl, H56.p_ves(H.ves_t(0.1, 0.25, posle=POSLE), **TT.BAZA), es=(e,)), e, "AFLT")
    return a, b, c, d


def ozh_tormoz(e=0):
    dni = H56.seriya(H.plan_n(TT.PLAN))
    a = H.ozhidaemye(TT.nets_bazy(dni, e), 0.2, 0.25)[0]
    b = H.ozhidaemye([-0.00390625] * 5, 0.390625, 0.5, chislo=17)[0]
    dp = H56.seriya(H.plan_n(PLAN_PER))
    c = H.ozhidaemye(TT.nets_bazy(dp, e)[2:], 0.15, 0.5)[0]
    nets = TT.nets_bazy(H56.seriya(H.plan_n(PLAN_PL)), e)
    d = H.ozhidaemye(nets, 0.1, 0.25, baza=H56.vesa_ruchnye_posle(nets, "ubytok", 1, 0.5))[0]
    return a, b, c, d


MUT_T = {      # имя: (модуль, было, стало, подменяемая функция)
    "strogo_vmesto_ne_menshe": (ves_tormoz, ">= tor.prosadka", "> tor.prosadka", "schet"),
    "ryad_bez_tormoza": (ves_tormoz, "s, ves[D], mn, comm, lo)", "s, baza.get(D, 1.0), mn, comm, lo)", "schet"),
    "den_D_v_prosadke": (ves_tormoz, "        tormozim = prosadka_na(net, start, D - lo) >= tor.prosadka\n",
                         "        for t, s in po_dnyam[D]:\n            dobavit(net[imena.index(t)], ryady[t], pa_pb[t][0], s, baza.get(D, 1.0), mn, comm, lo)\n"
                         "        tormozim = prosadka_na(net, start, D - lo + 1) >= tor.prosadka\n", "schet"),
    "baza_posle_poteryana": (ves_tormoz, "ves[D] = baza.get(D, 1.0) * (", "ves[D] = 1.0 * (", "schet"),
    "ryad_s_nachala_dannyh": (ves_dnya, "po_dnyam, comm, baza, pa_pb)", "po_dnyam, comm, baza, {t: (0, b) for t, (a, b) in pa_pb.items()})", "vesa"),      # период показателей — с первого бара данных
}


@pytest.mark.parametrize("e", [0, 1])
def test_tormoz_izvestnyj_otvet_na_nastoyashchem_kode(e):
    assert sc_tormoz(e) == ozh_tormoz(e)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(MUT_T))
def test_mutanty_tormoza(imya, e, monkeypatch):
    modul, staroe, novoe, imya_f = MUT_T[imya]
    m = K25.mutirovat(modul, staroe, novoe)
    monkeypatch.setattr(modul, imya_f, getattr(m, imya_f))
    assert sc_tormoz(e) != ozh_tormoz(e)


# ---- otrasl_odin ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
CASES_O = [({"LKOH": -3.0, "NVTK": -2.0}, {}), ({"LKOH": -3.0, "NVTK": -2.0}, {"rezhim": "vmeste"}), ({"LKOH": -3.0}, {}), ({"LKOH": -3.0, "NVTK": 2.0}, {}), ({"LKOH": -3.0, "SBER": -3.0}, {}), ({"LKOH": -3.0, "SBER": -3.0}, {"rezhim": "vmeste"})]
OZH_O = [{}, {"LKOH": 1.0, "NVTK": 1.0}, {"LKOH": 1.0}, {"LKOH": 1.0, "NVTK": -1.0}, {"LKOH": 1.0, "SBER": 1.0}, {}]


def sc_otrasl(e=0):
    return [TO.storony(z, e, **kw) for z, kw in CASES_O]


MUT_O = {
    "sama_bumaga_sosed": (otrasl_odin, "js = [est.index(t) for t in nb.sosedi(gruppy, tiker) if t in est]", "js = [est.index(t) for t in nb.sosedi(gruppy, tiker) + [tiker] if t in est]", "sosedi_z"),
    "chuzhie_gruppy_sosedi": (otrasl_odin, "js = [est.index(t) for t in nb.sosedi(gruppy, tiker) if t in est]", "js = [est.index(t) for t in est if t != tiker]", "sosedi_z"),
    "lyuboj_znak": (otrasl_odin, "dl, kr = mn <= -o.porog, mx >= o.porog", "dl = kr = np.fmax(np.abs(mn), np.abs(mx)) >= o.porog", "maska"),
    "rezhim_pereputan": (otrasl_odin, 'return (~dl, ~kr) if o.rezhim == "odin" else (dl, kr)', 'return (~dl, ~kr) if o.rezhim == "vmeste" else (dl, kr)', "maska"),
}


@pytest.mark.parametrize("e", [0, 1])
def test_otrasl_izvestnyj_otvet_na_nastoyashchem_kode(e):
    assert sc_otrasl(e) == OZH_O


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(MUT_O))
def test_mutanty_otrasl_odin(imya, e, monkeypatch):
    modul, staroe, novoe, imya_f = MUT_O[imya]
    m = K25.mutirovat(modul, staroe, novoe)
    monkeypatch.setattr(otrasl_odin, imya_f, getattr(m, imya_f))
    assert sc_otrasl(e) != OZH_O


# ---- vchera_obem ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
CASES_V = [(33.75, {"maks": 1.5}), (33.75, {"min": 1.5}), (34.0, {"maks": 1.5}), (34.0, {"min": 1.5}), (33.0, {"min": 1.5}), (33.0, {"maks": 1.5})]
OZH_V = [1.0, 1.0, None, 1.0, None, 1.0]


def sc_obem(e=0):
    return [TV.storona(x, e, **vob) for x, vob in CASES_V]


MUT_V = {
    "vchera_v_mediane": ("m = np.r_[np.nan, np.median(vn.okna(vd, okno), axis=1)[:-1]]", "m = np.median(vn.okna(vd, okno), axis=1)"),
    "obem_dnya_D": ("vchera = np.r_[np.nan, vd[:-1]]", "vchera = vd"),
    "granicy_strogie": ("return rho <= o.maks if o.maks is not None else rho >= o.min", "return rho < o.maks if o.maks is not None else rho > o.min"),
}


@pytest.mark.parametrize("e", [0, 1])
def test_obem_izvestnyj_otvet_na_nastoyashchem_kode(e):
    assert sc_obem(e) == OZH_V


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(MUT_V))
def test_mutanty_vchera_obem(imya, e, monkeypatch):
    m = K25.mutirovat(vchera_obem, *MUT_V[imya])
    monkeypatch.setattr(vchera_obem, "maska", m.maska)
    monkeypatch.setattr(vchera_obem, "otnoshenie", m.otnoshenie)
    assert sc_obem(e) != OZH_V
