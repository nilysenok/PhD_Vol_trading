"""K50, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. Для каждого поля ≥ 2 мутантов:
`maks_signalov_storony` (счёт по обеим сторонам, счёт после запрета коротких, граница строгая, стороны перепутаны); `cel_storon` (стороны перепутаны, обе стороны по `dlinnye`, поле игнорируется);
`povtor` (повтор после любого выхода, условие по low / high вместо close, без запаса баров, цепочка не ограничена, цель с бара входа, условие с бара выхода, цена e = 1 по закрытию).
Мутант «счёт после запрета» ловится на уровне числа сигналов дня: запрет зависит только от даты и у всех бумаг одинаков, поэтому на самих сделках он эквивалентен настоящему счёту."""
import kontr_pr_k28 as K
import kontr_pr_k37 as H
import kontr_pr_k50 as T
from moex_volatility.kontr.pravila import odin_storony, povtor, razryv_otkr, zapret_korotkih as zk

SHEST = {"AFLT": T.SHORT, "ALRS": T.SHORT, "HYDR": T.SHORT, "IRAO": T.SHORT, "LKOH": T.LONG, "SBER": T.LONG}
POKUPKI = {"LKOH": 1.0, "SBER": 1.0}
VN, UD, VV = T.VN, T.UD, T.T.VVERH
P1, P2 = T.T.pravila(povtor=1), T.T.pravila(povtor=2)


def s_mut(attr, mod, staroe, novoe):
    """Копия `razryv_otkr`, в которой модуль `attr` (`os_`, `pv`) заменён мутантной копией `mod`."""
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    setattr(r, attr, K.mut(mod, staroe, novoe))
    return r


def odin(modul, n=3, e=0):
    return T.torg(T.sd17(SHEST, {"maks_signalov_storony": n}, modul=modul), e)


def storony_n4(modul):
    return T.torg(T.sd17(SHEST, {"maks_signalov_storony": 4}, modul=modul))


def chislo(modul_os, tmp_path, monkeypatch):
    f = tmp_path / "z.csv"
    f.write_text("data_nachala,data_konca,chto,istochnik\n2015-01-13,2015-01-13,x,y\n", encoding="utf-8")
    monkeypatch.setattr(zk, "FAJL", f)
    zk._chitat.cache_clear()
    ist, _ = H.istochnik17(SHEST)
    p = T.variant17({"maks_signalov_storony": 3, "zapret_korotkih": True}).S1
    try:
        return list(modul_os.chislo(razryv_otkr.signal, razryv_otkr.napravleniya, ist, p, False, "osnovnaya", None).values())
    finally:
        zk._chitat.cache_clear()


def cel_sc(modul, a, b):
    dl = T.dd_(T.den(VN, b1=(VN, 98.0, VN, VN)))
    kr = T.dd_(T.den(VV, b0=(VV,) * 4, b1=(VV, VV, 103.0, VV)))
    p = T.T.pravila(cel_storon={"dlinnye": a, "korotkie": b})
    return T.tr(dl, p, 0, modul=modul), T.tr(kr, p, 0, modul=modul)


def u(o, cel):
    return o + cel * (101.0 - o)


def povt(modul, day, p=P1, e=0):
    return T.tr(T.dd_(day), p, e, modul=modul)


def den_zapas(b):
    k = {f"b{i}": T.plosk(97.0) for i in range(2, 12)} | {f"b{b}": T.plosk(96.0)}
    return T.den(97.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), **k)


# ---- известные ответы на настоящем коде ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_izvestnye_otvety_na_nastoyashchem_kode(tmp_path, monkeypatch):
    assert odin(razryv_otkr) == POKUPKI and storony_n4(razryv_otkr) == {**{t: -1.0 for t in ("AFLT", "ALRS", "HYDR", "IRAO")}, **POKUPKI}
    assert chislo(odin_storony, tmp_path, monkeypatch) == [[2, 4]]
    assert cel_sc(razryv_otkr, 0.25, 0.75) == ([T.rt(72, VN, 73, u(VN, 0.25), 1)], [T.rt(72, VV, 83, VV, -1)])
    assert [t[0] for t in povt(razryv_otkr, T.DEN12, P2)] == [72.0, 74.0, 77.0] and povt(razryv_otkr, T.den(VN)) == [T.rt(72, VN, 83, VN, 1)]


# ---- maks_signalov_storony -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_schet_po_obeim_storonam():
    m = s_mut("os_", odin_storony, "chislo_dnej.get(int(x), (0, 0))[i] <= n", "sum(chislo_dnej.get(int(x), (0, 0))) <= n")
    assert odin(m) == {} != odin(razryv_otkr)


def test_mutant_schet_posle_zapreta_korotkih(tmp_path, monkeypatch):
    m = K.mut(odin_storony, "a & (d.baru >= vn.MIN_BAROV)]]", "a & (d.baru >= vn.MIN_BAROV) & ((i == 0) | __import__('moex_volatility.kontr.pravila.zapret_korotkih', fromlist=['maska']).maska(vh, d))]]")
    assert chislo(m, tmp_path, monkeypatch) == [[2, 0]] != chislo(odin_storony, tmp_path, monkeypatch)


def test_mutant_granica_strogaya():
    m = s_mut("os_", odin_storony, "[i] <= n", "[i] < n")
    assert storony_n4(m) == POKUPKI != storony_n4(razryv_otkr)


def test_mutant_storony_pereputany():
    m = s_mut("os_", odin_storony, "for i in (0, 1))", "for i in (1, 0))")
    assert odin(m) == {t: -1.0 for t in ("AFLT", "ALRS", "HYDR", "IRAO")} != odin(razryv_otkr)


# ---- cel_storon -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_celi_storon_pereputany():
    m = s_mut("os_", odin_storony, "r.cel_storon.dlinnye if s > 0 else r.cel_storon.korotkie", "r.cel_storon.korotkie if s > 0 else r.cel_storon.dlinnye")
    assert cel_sc(m, 0.25, 0.75) != cel_sc(razryv_otkr, 0.25, 0.75)


def test_mutant_obe_storony_po_dlinnye():
    m = s_mut("os_", odin_storony, "else r.cel_storon.korotkie)", "else r.cel_storon.dlinnye)")
    assert cel_sc(m, 0.75, 0.25) != cel_sc(razryv_otkr, 0.75, 0.25)


def test_mutant_cel_storon_ignoriruetsya():
    m = s_mut("os_", odin_storony, "return {1: r, -1: r} if r.cel_storon is None else {1: replace(r, cel=cel(r, 1)), -1: replace(r, cel=cel(r, -1))}", "return {1: r, -1: r}")
    assert cel_sc(m, 0.25, 0.75) != cel_sc(razryv_otkr, 0.25, 0.75)


# ---- povtor ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_povtor_posle_lyubogo_vyhoda():
    m = s_mut("pv", povtor, "    if hit is None:\n        return []\n    j, out, O = hit[0], [], vh.o[f]", "    j, out, O = f if hit is None else hit[0], [], vh.o[f]")
    assert povt(m, T.den(VN), P2) != povt(razryv_otkr, T.den(VN), P2) == [T.rt(72, VN, 83, VN, 1)]


def test_mutant_uslovie_po_low_vmesto_close():
    m = s_mut("pv", povtor, "if s * (vh.c[b] - O) <= 0:", "if (vh.l[b] <= O if s > 0 else vh.h[b] >= O):")
    d = T.den(97.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=(97.0, 97.0, 95.5, 97.0))
    assert povt(razryv_otkr, d, P2) == [T.rt(72, VN, 73, UD, 1)] and povt(m, d, P2) != povt(razryv_otkr, d, P2)


def test_mutant_uslovie_po_high_vmesto_close_u_korotkoj():
    m = s_mut("pv", povtor, "if s * (vh.c[b] - O) <= 0:", "if (vh.l[b] <= O if s > 0 else vh.h[b] >= O):")
    u_ = T.T.U_KR
    d = T.den(105.0, b0=(VV,) * 4, b1=(VV, VV, 103.0, VV), b2=(105.0, 107.0, 105.0, 105.0))                    # high 107 ≥ O, close 105 < O: возврата нет
    dd = [K.pl(c) for c in K.ISTORIYA] + [d]
    assert T.tr(dd, P1, 0, modul=razryv_otkr) == [T.rt(72, VV, 73, u_, -1)] and T.tr(dd, P1, 0, modul=m) != T.tr(dd, P1, 0, modul=razryv_otkr)


def test_mutant_bez_zapasa_barov():
    m = s_mut("pv", povtor, "ZAPAS = 6", "ZAPAS = 0")
    assert povt(razryv_otkr, den_zapas(6)) == [T.rt(72, VN, 73, UD, 1)] != povt(m, den_zapas(6))


def test_mutant_cepochka_ne_ogranichena():
    m = s_mut("pv", povtor, "while len(out) < n:", "while True:")
    d = TD24()
    assert len(povt(razryv_otkr, d, P1)) == 2 and len(povt(m, d, P1)) > 2


def test_mutant_cel_s_bara_vhoda():
    m = s_mut("pv", povtor, "hit = urovni(vh, x[0], l, s, U, None, 1)", "hit = urovni(vh, x[0], l, s, U, None, 0)")
    d = T.den(96.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=(96.0, 98.7, 96.0, 96.0))
    assert povt(razryv_otkr, d) == [T.rt(72, VN, 73, UD, 1), T.rt(74, 96.0, 83, 96.0, 1)] and povt(m, d) != povt(razryv_otkr, d)


def test_mutant_uslovie_s_bara_vyhoda():
    m = s_mut("pv", povtor, "for b in range(j + 1, l + 1):", "for b in range(j, l + 1):")
    assert povt(m, T.DEN12) != povt(razryv_otkr, T.DEN12)


def test_mutant_cena_vhoda_e1_po_zakrytiyu():
    m = s_mut("pv", povtor, "return ie, (vh.c[b] if e == 0 else vh.o[ie])", "return ie, vh.c[b]")
    d = T.den(95.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=T.plosk(96.0), b3=T.plosk(96.3), b4=(96.3, 98.6, 96.3, 96.3))
    assert povt(razryv_otkr, d, e=1)[1] == T.rt(75, 96.3, 76, UD, 1) and povt(m, d, e=1)[1] != povt(razryv_otkr, d, e=1)[1]


def TD24():
    b = {f"b{i}": (96.0, 98.7, 96.0, 96.0) for i in range(1, 24, 2)}
    return T.den(96.0, 24, b0=T.PLOSKIJ, **b)
