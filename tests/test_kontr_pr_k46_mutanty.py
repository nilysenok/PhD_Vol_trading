"""K46, мутанты (подложенные ошибки): сценарии с известным ответом (правильный результат доказан тестами `_shok.py`, `_vchera.py`, `_ili.py`) обязаны на мутантной копии модуля дать ДРУГОЙ результат;
на настоящем модуле сценарий даёт ожидаемое. Поля: `shok` (15 мутантов), `vchera_z` / `vchera_polosa` (10), `ili` (6)."""
import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k46 as T
import pytest

from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import ili, razryv_otkr, shok, vchera_sila
from test_kontr_pr_k46_vchera import ZAKR_K, ZAKR_L, den as den_v

SEC = (100.0, 100.0, 89.0, 90.0)
CEL6 = (98.5, 99.2, 98.4, 98.9)


def idx(a):
    return [int(i) for i in a.nonzero()[0]]


def podpis_shok(m):
    """Сигналы (сторона, время, бар решения, последний бар, окно σ, предыдущий бар у полосы) и сделки (вход, цена, цель, удержание, конец дня, одна позиция, maks_signalov)."""
    out = []
    sig = lambda dni, p: [idx(x) for x in T.signal_shok(dni, p, m)]
    dd = lambda **kw: [T.den_shok(**kw), T.den_shok()]
    out += [sig(dd(b5=T.VYBROS), T.pravila_shok("z")), sig(dd(b5=T.VYBROS_VVERH), T.pravila_shok("z")), sig(dd(b10=T.VYBROS), T.pravila_shok("z")), sig(dd(b11=T.VYBROS), T.pravila_shok("z"))]
    out += [sig(dd(b5=T.VYBROS), T.pravila_shok("z", porog=x)) for x in (18.0, 19.0)]
    out += [sig(dd(b5=T.VYBROS), T.pravila_shok("z", s=s, do=do)) for s, do in (("10:40", "10:40"), ("10:50", "11:40"), ("09:50", "10:30"))]
    out += [sig(dd(b5=T.VYBROS, b6=(98.0, 98.1, 97.9, 97.95)), T.pravila_shok("polosa")), sig(dd(b5=T.VYBROS_VVERH), T.pravila_shok("polosa")), sig(dd(b5=T.VYBROS), T.pravila_shok("polosa")),
            sig(dd(b5=T.VYBROS, b6=(98.0, 98.1, 97.9, 97.95)), T.pravila_shok("polosa", porog=1.0))]            # при k = 1: C(b−1) = 98 уже ниже границы 98,7 — бар 6 сигнала не даёт
    sd = lambda dni, e=0, ist=None, **kw: T.sdelki_shok(ist or K.istochnik(dni), T.pravila_shok(**kw), e, modul=m)
    out += [sd(dd(b5=T.VYBROS, b6=CEL6), e, cel=0.5) for e in (0, 1)] + [sd(dd(b5=T.VYBROS), e, h=3) for e in (0, 1)] + [sd(dd(b9=T.VYBROS), 0, h=5), sd(dd(b10=T.VYBROS), 1, h=5)]
    out += [sd(dd(b5=T.VYBROS, b7=SEC), 0, h=h) for h in (1, 3)] + [sd(dd(b5=T.VYBROS_VVERH), 0, h=3), sd(dd(b5=T.VYBROS_VVERH), 0, napravleniya="dlinnye"), sd(dd(b5=T.VYBROS), 0, sila="polosa", h=3)]
    for maks in (1, 2):
        for dni_b in (dd(b5=T.VYBROS), dd(b7=T.VYBROS)):
            ist = T.ist_dvuh(dd(b5=T.VYBROS), dni_b)
            p = T.pravila_shok("z", maks=maks)
            out.append(T.sdelki_shok(ist, p, 0, m.chislo_signalov(ist, p, False, "osnovnaya"), modul=m))
    return out


def podpis_vchera(m, monkeypatch):
    monkeypatch.setattr(razryv_otkr, "vs", m)
    out = []
    for sila, por in (("vchera_z", 2.0), ("vchera_polosa", 1.0)):
        p = T.pravila_vchera(sila, porog=por)
        out += [[idx(x) for x in T.signal_vchera(z, K.pl(z[-1]), p, m)] for z in (ZAKR_L, ZAKR_K, ZAKR_L[:-1] + [100.5], ZAKR_L[:-1] + [100.0], ZAKR_L[:-1] + [99.88], [100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 95.0, 94.0])]
    out += [[idx(x) for x in T.signal_vchera(ZAKR_L, K.pl(96.0), T.pravila_vchera("vchera_z", porog=x), m)] for x in (3.6, 3.7)]
    p = T.pravila_vchera("vchera_z")
    out += [T.sdelki_vchera(z, den_v(o, h2=98.5 if z is ZAKR_L else None, l2=102.0 if z is ZAKR_K else None), p, e) for z, o in ((ZAKR_L, 95.0), (ZAKR_L, 98.0), (ZAKR_L, 97.9), (ZAKR_K, 106.0), (ZAKR_K, 102.5)) for e in (0, 1)]
    return out


def podpis_ili(m, monkeypatch):
    monkeypatch.setattr(razryv_otkr, "il", m)
    def sig(o, osn, ili_=None, zakr=T42.ZAKR):
        kw = {} if ili_ is None else {"ili": {"sila": ili_[0], "okno": ili_[1], "porog": ili_[2]}}
        r = T42.s2(T42.blok(*osn, **kw)).razryv_otkr
        dl, kr = T42.signal(T42.dni_doh(o, zakr), r)
        return bool(dl[-1]), bool(kr[-1])
    z15, pd25, pd10 = ("z", 5, 1.5), ("polosa_doh", 5, 2.5), ("polosa_doh", 5, 1.0)
    pd05, vv = ("polosa_doh", 5, 0.5), (100.0, 110.0, 121.0, 133.1, 146.41, 163.9792)
    return [sig(90.0, z15, pd25), sig(95.0, ("z", 5, 3.0), pd10), sig(85.0, z15, pd10), sig(104.0, z15, pd25), sig(95.0, ("z", 10, 1.5), pd10), sig(95.0, ("z", 10, 1.5), ("polosa_doh", 5, 9.0)),
            sig(172.0, pd05, pd05, vv), sig(96.0, z15, pd10), sig(96.0, ("z", 5, 3.0), ("polosa_doh", 5, 9.0))]


SHOK = {
    "okno_vklyuchaet_bar_b": ("w = sliding_window_view(x[a - m:b - 1], m)", "w = sliding_window_view(x[a - m + 1:b], m)"),
    "ddof_0": ("np.std(w, axis=1, ddof=1)", "np.std(w, axis=1, ddof=0)"),
    "polosa_bez_usloviya_predydushchego_bara": ("return (c < niz) & (c1 >= niz) & ok, (c > verh) & (c1 <= verh) & ok", "return (c < niz) & ok, (c > verh) & ok"),
    "storony_polosy_perepytany": ("return (c < niz) & (c1 >= niz) & ok, (c > verh) & (c1 <= verh) & ok", "return (c > verh) & (c1 <= verh) & ok, (c < niz) & (c1 >= niz) & ok"),
    "storony_z_perepytany": ("return bol & (dh < 0) & ok, bol & (dh > 0) & ok", "return bol & (dh > 0) & ok, bol & (dh < 0) & ok"),
    "posledniy_bar_dnya_dopuskaetsya": ("ok[d.kon] = False", "pass"),
    "do_isklyuchaetsya": ("(mn <= vn.vremya(r.do))", "(mn < vn.vremya(r.do))"),
    "s_isklyuchaetsya": ("(mn >= vn.vremya(r.s))", "(mn > vn.vremya(r.s))"),
    "vhod_sleduyushchij_bar_po_zakrytiyu_b": ("vh.o[ie] if e else vh.c[b]", "vh.c[b]"),
    "cel_ot_otkrytiya_b": ("vh.c[b] + r.cel * (vh.o[b] - vh.c[b])", "vh.o[b] + r.cel * (vh.o[b] - vh.c[b])"),
    "cel_v_bare_signala": ("ro.urovni(vh, ie, x, s, U, None, 1 - e)", "ro.urovni(vh, ie, x, s, U, None, 0)"),
    "uderzhanie_za_konec_dnya": ("ie, x = b + e, min(b + r.uderzhanie, kn)", "ie, x = b + e, b + r.uderzhanie"),
    "pozitsiya_ne_derzhit_signaly": ("b <= zanyat or ", ""),
    "maks_signalov_nestrogo": ("chislo.get(int(vh.t[b]), 0) > r.maks_signalov", "chislo.get(int(vh.t[b]), 0) >= r.maks_signalov"),
    "chislo_po_dnyam_a_ne_po_baram": ("out[int(x)] = out.get(int(x), 0) + 1", "out[int(x) // vn.SUTKI] = out.get(int(x) // vn.SUTKI, 0) + 1"),
}
VCHERA = {
    "vcherashnij_den_v_okne_sigma": ("return np.r_[np.full((1, okno), np.nan), w[:-1]]", "return w"),
    "z_ddof_0": ("s = np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))", "s = np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=0))"),
    "polosa_ddof_0": ("sma, s = w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))", "sma, s = w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=0))"),
    "z_storony_perepytany": ("return rr < -r.porog * s, rr > r.porog * s", "return rr > r.porog * s, rr < -r.porog * s"),
    "polosa_pozavchera_ne_proveryaetsya": ("vnutri = (c2 >= niz) & (c2 <= verh)", "vnutri = True"),
    "polosa_storony_perepytany": ("return (c1 < niz) & vnutri, (c1 > verh) & vnutri", "return (c1 > verh) & vnutri, (c1 < niz) & vnutri"),
    "polosa_vcherashnee_zakrytie_v_okne": ("w = okno_vcherashnee(cl, r.okno)", "w = vn.okna(cl, r.okno)"),
    "otkrytie_na_celi_dopuskaetsya": ("return s * (vh.o[d.nach[k]] - u) < 0, u", "return s * (vh.o[d.nach[k]] - u) <= 0, u"),
    "otkrytie_za_cel_yu_dopuskaetsya": ("return s * (vh.o[d.nach[k]] - u) < 0, u", "return True, u"),
    "cel_v_druguyu_storonu": ("u = d.cl[k - 1] + cel * (d.cl[k - 2] - d.cl[k - 1])", "u = d.cl[k - 1] + cel * (d.cl[k - 1] - d.cl[k - 2])"),
}
ILI = {
    "storona_po_usloviyu_a_ne_po_razryvu": ("return est & (g < 0), est & (g > 0)", "return a[0] | b[0], a[1] | b[1]"),
    "storony_perepytany": ("return est & (g < 0), est & (g > 0)", "return est & (g > 0), est & (g < 0)"),
    "ili_ne_uchityvaetsya": ("est = a[0] | a[1] | b[0] | b[1]", "est = a[0] | a[1]"),
    "i_vmesto_ili": ("est = a[0] | a[1] | b[0] | b[1]", "est = (a[0] | a[1]) & (b[0] | b[1])"),
    "okno_ili_ot_osnovnogo": ("okno=r.ili.okno", "okno=r.okno"),
    "porog_ili_ot_osnovnogo": ("porog=r.ili.porog", "porog=r.porog"),
}


def test_nastoyashchie_podpisi_raznoobrazny(monkeypatch):
    """Контроль значимости сценариев: у настоящих модулей подписи содержат и сигналы, и их отсутствие, и сделки в обе стороны."""
    plosko = lambda x: [y for z in x for y in plosko(z)] if isinstance(x, (list, tuple)) else [x]
    for p in (podpis_shok(shok), podpis_vchera(vchera_sila, monkeypatch), podpis_ili(ili, monkeypatch)):
        assert any(any(plosko(x)) for x in p) and any(not any(plosko(x)) for x in p)        # есть сценарии с сигналом (сделкой) и без
    assert any(s[4] == -1 for x in podpis_shok(shok) if x and isinstance(x[0], tuple) for s in x) and any(s[4] == 1 for x in podpis_shok(shok) if x and isinstance(x[0], tuple) for s in x)
    assert len({str(x) for x in podpis_shok(shok)}) >= 12


@pytest.mark.parametrize("imya", sorted(SHOK))
def test_mutant_shok_padaet(imya):
    staroe, novoe = SHOK[imya]
    assert podpis_shok(mutirovat(shok, staroe, novoe)) != podpis_shok(shok), imya


@pytest.mark.parametrize("imya", sorted(VCHERA))
def test_mutant_vchera_padaet(imya, monkeypatch):
    staroe, novoe = VCHERA[imya]
    mut = mutirovat(vchera_sila, staroe, novoe)
    assert podpis_vchera(mut, monkeypatch) != podpis_vchera(vchera_sila, monkeypatch), imya


@pytest.mark.parametrize("imya", sorted(ILI))
def test_mutant_ili_padaet(imya, monkeypatch):
    staroe, novoe = ILI[imya]
    mut = mutirovat(ili, staroe, novoe)
    assert podpis_ili(mut, monkeypatch) != podpis_ili(ili, monkeypatch), imya


def test_mutant_otkrytie_za_cel_yu_v_sdelkah_padaet():
    """Мутант интеграции: `if not godno:` → `if False:` — сделка при открытии за целью появляется."""
    mut = mutirovat(razryv_otkr, "if not godno:", "if False:")
    p = T.pravila_vchera("vchera_z")
    assert T.sdelki_vchera(ZAKR_L, den_v(99.0), p, 0) == [] and T.sdelki_vchera(ZAKR_L, den_v(99.0), p, 0, modul=mut) != []
