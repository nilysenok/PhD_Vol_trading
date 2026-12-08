"""K58, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. ≥ 3 мутанта на поле:
`razryv_otkr.porog_sigma` (пороги класса только у основного условия, класс перепутан, «≥» вместо «>», день D в σ), `ili` с `sila = kvantil` (день D в истории, меньше `okno` значений, «≤» вместо «<», стороны перепутаны,
«>» вместо «≥»), `razryv_otkr.cel_sigma` (запас до общей цели, класс перепутан, «≥» вместо «>», цель класса для всех бумаг, цель класса не применяется к уровню). Источник строится заново на каждый прогон."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k58 as H
import test_kontr_pr_k58_klassy as TK
from moex_volatility.kontr.pravila import cel_sigma, klass_sigma, kvantil, porog_sigma, razryv_otkr, storony

B = H.BUMAGI


def kopiya(**atr):
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    r.__dict__.update(atr)
    return r


def patch(monkeypatch, modul, imya, staroe, novoe):
    """Мутант функции `imya` модуля `modul` ставится в настоящий модуль (класс σ и пороги читаются через него)."""
    monkeypatch.setattr(modul, imya, getattr(K.mut(modul, staroe, novoe), imya))
    return razryv_otkr


# ---- porog_sigma ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
P_ILI = H.pravila(porog_storon={"dlinnye": 5.0, "korotkie": 5.0}, ili={"sila": "polosa_doh", "okno": 20, "porog": 2.0}, porog_sigma={"klass": "vysokaya", "dlinnye": 5.0, "korotkie": 2.1})


def sc_ps(modul):
    a = H.storony(H.baru(TK.plan_z(2.0), TK.porog("vysokaya"), es=(0,), modul=modul), 0)
    b = H.storony(H.baru(TK.plan_z(-2.0), P_ILI, es=(0,), modul=modul), 0)
    return a, b


REAL_PS = ({t: 1 for t in H.VYS}, {t: -1 for t in H.VYS})
STR_AB = "    a, b = s(o.dlinnye, o.korotkie), s(ps.dlinnye, ps.korotkie)\n"
STR_MASKA = '    return vys if klass == "vysokaya" else niz\n'
STR_PRIZ = "    return opr & (sig > m), opr & ~(sig > m)\n"
STR_SIG = "    sig = vn.sigma_dnej(d.cl, OKNO)\n"


def mut_ps(imya, monkeypatch):
    if imya == "tolko_osnovnoe":
        return patch(monkeypatch, porog_sigma, "signal", STR_AB, "    a0 = st.signal(signal_odno, vh, d, replace(r, porog_sigma=None, ili=None, porog_storon=st.PorogStoron(o.dlinnye, o.korotkie)), ind)\n"
                     "    b = s(ps.dlinnye, ps.korotkie)\n    a = (a0[0] | b[0], a0[1] | b[1])\n")
    if imya == "klass_pereputan":
        return patch(monkeypatch, klass_sigma, "maska", STR_MASKA, '    return niz if klass == "vysokaya" else vys\n')
    if imya == "bolshe_ili_ravno":
        return patch(monkeypatch, klass_sigma, "priznaki", STR_PRIZ, "    return opr & (sig >= m), opr & ~(sig >= m)\n")
    return patch(monkeypatch, klass_sigma, "priznaki", STR_SIG, "    sig = np.r_[vn.sigma_dnej(d.cl, OKNO)[1:], np.nan]\n")           # день D в σ


MUT_PS = ["tolko_osnovnoe", "klass_pereputan", "bolshe_ili_ravno", "den_D_v_sigme"]


def test_porog_sigma_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_ps(razryv_otkr) == REAL_PS


@pytest.mark.parametrize("imya", MUT_PS)
def test_mutanty_porog_sigma(imya, monkeypatch):
    assert sc_ps(mut_ps(imya, monkeypatch)) != REAL_PS


# ---- kvantil --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
C = H.CENY
CASES = [(C + [101.5], 0.99, 0.6), (C + [101.5], 0.99, 0.61), (C + [101.0], 0.99, 0.4), (C + [101.0], 0.99, 0.41), (C + [98.5], 0.6, 0.99), (C + [98.5], 0.99, 0.6), (C + [101.0], 0.99, 0.5),
         ([100.0, 100.5, 100.0, 100.5, 100.0, 110.0], 0.5, 0.5), ([100.0, 100.5, 100.0, 100.5, 100.0, 100.5, 110.0], 0.5, 0.5)]
REAL_KV = [-1, None, -1, None, 1, None, None, None, -1]


def sc_kv(modul):
    return [H.storona(c, ql, qs, modul=modul) for c, ql, qs in CASES]


STR_OKNA = "        w = vn.okna(a, okno)\n"
STR_RET = "        return (p >= r.porog) & (g < 0), (p >= r.porog) & (g > 0)\n"
MUT_KV = {
    "den_D_v_istorii": lambda: kopiya(kq=K.mut(kvantil, STR_OKNA, "        w = vn.okna(np.r_[a[1:], np.nan], okno)\n")),
    "menshe_okno_znachenij": lambda: kopiya(kq=K.mut(kvantil, "np.isfinite(w).all(axis=1)", "np.isfinite(w).any(axis=1)")),
    "ne_bolshe_vmesto_menshe": lambda: kopiya(kq=K.mut(kvantil, "(w < a[:, None])", "(w <= a[:, None])")),
    "strogo_bolshe_q": lambda: kopiya(kq=K.mut(kvantil, STR_RET, "        return (p > r.porog) & (g < 0), (p > r.porog) & (g > 0)\n")),
}


def test_kvantil_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_kv(razryv_otkr) == REAL_KV


@pytest.mark.parametrize("imya", sorted(MUT_KV))
def test_mutanty_kvantil(imya):
    assert sc_kv(MUT_KV[imya]()) != REAL_KV


def test_mutant_kvantil_porogi_storon_pereputany(monkeypatch):
    """Порог `dlinnye` условия `kvantil` берёт значение `korotkie` (подстановка порога стороны в `storony.signal_svoi_ili`): сторона по знаку разрыва сохраняется (объединение условий), но порог не тот."""
    mut = patch(monkeypatch, storony, "signal_svoi_ili", "s(ps.dlinnye, ip.dlinnye)[0]", "s(ps.dlinnye, ip.korotkie)[0]")
    assert sc_kv(mut) != REAL_KV


# ---- cel_sigma ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
PLAN_W = {t: [("W", 3.0)] for t in B}


def sc_cs(modul):
    """(доход сделок при цели класса: vysokaya 0,25 и nizkaya 0,9; бумаги, прошедшие `zapas_do_celi` 3 % при цели vysokaya 0,05)."""
    g = [{t: round(v[2], 9) for t, v in H.pervye(H.baru(PLAN_W, H.pravila(cel_sigma={"klass": k, "cel": x}), es=(0,), modul=modul), 0).items()} for k, x in (("vysokaya", 0.25), ("nizkaya", 0.9))]
    z = H.storony(H.baru({t: [("L", 3.0)] for t in B}, H.pravila(zapas_do_celi=3.0, cel_sigma={"klass": "vysokaya", "cel": 0.05}), es=(0,), modul=modul), 0)
    return g, sorted(z)


REAL_CS = ([{t: round(TK.gross(H.AMP[t], x if t in svoi else 0.5), 9) for t in B} for x, svoi in ((0.25, H.VYS), (0.9, H.NIZ))], [B[8]])
STR_CEL = "replace(r, cel=o.cel) if ks.maska(vh, o.klass)[k] else r"
STR_ZAP = "zdc.otkryvat(r.zapas_do_celi, vh.o[ie] if pe is None else pe, U, s)"


def mut_cs(imya, monkeypatch):
    if imya == "zapas_do_obshchej_celi":
        return K.mut(razryv_otkr, STR_ZAP, "zdc.otkryvat(r.zapas_do_celi, vh.o[ie] if pe is None else pe, vh.o[f] + rs[s].cel * (cp - vh.o[f]), s)")
    if imya == "klass_pereputan":
        return kopiya(cs=K.mut(cel_sigma, STR_CEL, "replace(r, cel=o.cel) if not ks.maska(vh, o.klass)[k] else r"))
    if imya == "bolshe_ili_ravno":
        return patch(monkeypatch, klass_sigma, "priznaki", STR_PRIZ, "    return opr & (sig >= m), opr & ~(sig >= m)\n")
    if imya == "cel_dlya_vseh":
        return kopiya(cs=K.mut(cel_sigma, STR_CEL, "replace(r, cel=o.cel) if True else r"))
    return K.mut(razryv_otkr, "else vh.o[f] + r.cel * (cp - vh.o[f])", "else vh.o[f] + rs[s].cel * (cp - vh.o[f])")                              # уровень цели — прежний `cel`


MUT_CS = ["zapas_do_obshchej_celi", "klass_pereputan", "bolshe_ili_ravno", "cel_dlya_vseh", "uroven_po_obshchej_celi"]


def test_cel_sigma_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_cs(razryv_otkr) == REAL_CS


@pytest.mark.parametrize("imya", MUT_CS)
def test_mutanty_cel_sigma(imya, monkeypatch):
    assert sc_cs(mut_cs(imya, monkeypatch)) != REAL_CS
