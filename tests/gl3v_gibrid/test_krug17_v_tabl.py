"""Круг 17, часть В (Z32, К20): таблицы. Правило принятия «в лоб» без смягчения («попробуй сломать»: full не ниже на одном горизонте, т2019 выше на 1e-9 и на 1e-13, выигрыш контроля, пустой слой на всех или на части горизонтов, перепутанный знак);
Г17в = Г16д, если слой не принят, и = слою, если принят; записанные таблицы согласованы с правилом; ряды Г16д круга 17 равны рядам круга 16; свод реестров (лист `k17v`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug17_v_tabl as T, svod_reestrov as SV

OUT = T.OUT_T
H = (1, 5, 22)


def rez(base_full=(0.30, 0.56, 0.74), sloj_full=(0.29, 0.55, 0.73), base_t=(0.22, 0.33, 0.39), sloj_t=(0.22, 0.32, 0.38), kon_full=(0.30, 0.57, 0.75)):
    rows = []
    for h, bf, sf, bt, st, kf in zip(H, base_full, sloj_full, base_t, sloj_t, kon_full):
        rows += [dict(pravilo="G16d", h=h, period="full", m17=bf), dict(pravilo="G17v_sloj", h=h, period="full", m17=sf), dict(pravilo="G17v_k", h=h, period="full", m17=kf),
                 dict(pravilo="G16d", h=h, period="T2019", m17=bt), dict(pravilo="G17v_sloj", h=h, period="T2019", m17=st)]
    return pd.DataFrame(rows)


IZM = {1: True, 5: True, 22: True}


def test_prinyatie_vse_uslovviya_vypolneny():
    pr = T.prinyatie(rez(), IZM)
    assert pr["prinyat"] and pr["ne_pust_na"] == [1, 5, 22]


@pytest.mark.parametrize("kw,fragment", [
    (dict(sloj_full=(0.29, 0.5601, 0.73)), "на full не ниже Г16д: h5"),          # на h5 слой выше основы
    (dict(sloj_full=(0.30, 0.55, 0.73)), "на full не ниже Г16д: h1"),            # ровно равен — не «ниже»
    (dict(sloj_t=(0.22 + 1e-9, 0.32, 0.38)), "на т2019 выше Г16д: h1"),          # выше на 1e-9 > допуска 1e-12
    (dict(kon_full=(0.30, 0.54, 0.75)), "контроль дал выигрыш: h5"),              # контроль ниже основы на full
])
def test_prinyatie_ne_prinyat_i_prichina(kw, fragment):
    pr = T.prinyatie(rez(**kw), IZM)
    assert not pr["prinyat"] and fragment in pr["prichina"]


def test_prinyatie_dopusk_1e_12_na_t2019_i_pustye_gorizonty():
    assert T.prinyatie(rez(sloj_t=(0.22 + 1e-13, 0.32, 0.38)), IZM)["prinyat"]  # выше на 1e-13 — в допуске
    assert not T.prinyatie(rez(), dict.fromkeys(H, False))["prinyat"]  # слой пуст всюду — не принят
    pr = T.prinyatie(rez(sloj_full=(0.31, 0.55, 0.73)), {1: False, 5: True, 22: True})  # h1 пуст — его числа не смотрятся
    assert pr["prinyat"] and pr["ne_pust_na"] == [5, 22]


def test_pereputannyj_znak_prinyatie_ne_prinimaet_vyshe_za_nizhe():
    r = rez(base_full=(0.29, 0.55, 0.73), sloj_full=(0.30, 0.56, 0.74))  # слой выше основы на всех горизонтах full
    assert not T.prinyatie(r, IZM)["prinyat"]


# ---- записанные таблицы -------------------------------------------------------------------------------------------------------------------------
def test_zapisannye_tablicy_soglasovany_s_pravilom_i_g17v_ravno_g16d_ili_sloyu():
    r, s = pd.read_csv(OUT / "REZ_V.csv"), pd.read_csv(OUT / "SLOI_V.csv")
    prinyat = (s[s["sloj"] == "Об"]["prinyat"] == "принят").all()
    assert (s[s["sloj"] == "Об"]["prinyat"].nunique() == 1) and set(s["sloj"]) == {"Об", "Об контроль", "Г17в"}
    izm = {h: bool((s[(s["sloj"] == "Об") & (s["h"] == h)]["pust_na_gorizonte"] == "нет").all()) for h in H}
    pr = T.prinyatie(r, izm)
    assert pr["prinyat"] == prinyat and pr["prichina"] == s[s["sloj"] == "Об"]["prichina"].iloc[0]
    g = r.set_index(["pravilo", "h", "period"])["m17"]
    for h in H:
        for per in ("full", "full_bez2022", "T2019"):
            assert g[("G17v", h, per)] == g[("G17v_sloj" if prinyat else "G16d", h, per)]  # Г17в: слой, если принят, иначе Г16д


def test_prirashchenie_i_kontrol_v_tablicah_soglasovany_s_rez():
    r, s, k = (pd.read_csv(OUT / f"{n}_V.csv") for n in ("REZ", "SLOI", "KONTROL"))
    g = r.set_index(["pravilo", "h", "period"])["m17"]
    for x in s[s["sloj"] == "Об"].itertuples():
        assert abs(x.prirashchenie - (g[("G17v_sloj", x.h, x.period)] - g[("G16d", x.h, x.period)])) < 1e-12
    for x in k.itertuples():
        assert (x.vyigrysh_net == "да") == (g[("G17v_k", x.h, x.period)] >= g[("G16d", x.h, x.period)])  # «выигрыша нет» — М17 контроля не ниже Г16д


def test_ryady_g16d_kruga_17_ravny_ryadam_kruga_16_i_nabor_rjadov():
    a, b = puti_dirs()
    svoi = sorted(f"{i}_{s}_h{h}.parquet" for i in T.CEPI for s in SREZY for h in H)  # имена из `ryady` части В: три ряда × четыре среза × три горизонта
    fs = svoi_fajly(a)
    assert len(svoi) == 3 * 4 * 3 and fs == svoi  # ровно свои 36; чужие ряды (части А, Б: G17d, G17m, …) в каталоге не мешают
    for p in a.glob("G16d_*.parquet"):
        x, y = pd.read_parquet(p), pd.read_parquet(b / p.name)
        assert list(x.columns) == ["ticker", "date", "tp", "f", "rv", "loss"] and len(x) == len(y) and np.abs(x["f"].to_numpy() / y["f"].to_numpy() - 1).max() < 1e-9


SREZY = ("full", "T2019", "Y2026", "pul2026_2017_2025")


def svoi_fajly(a):
    """Файлы каталога с рядами части В: имя начинается с `<ряд>_<срез>_h`, ряд из `CEPI` (G16d, G17v_sloj, G17v)."""
    return sorted(p.name for p in a.glob("*.parquet") if any(p.name.startswith(f"{i}_{s}_h") for i in T.CEPI for s in SREZY))


def puti_dirs():
    from models_v2.gl3v.gibrid import krug17_v as K
    return K.OUT_D, K.K16_D


def test_yachejki_dolya_okolo_10_procentov_i_mnozhitel_v_predelah():
    y = pd.read_csv(OUT / "YACHEJKI_V.csv")
    t = y[y["god"] == 0]
    assert len(t) == 3 and ((t["dolya_vsplesk"] > 0.09) & (t["dolya_vsplesk"] < 0.12)).all() and (t["dolya_yachejki"] <= t["dolya_vsplesk"]).all()  # исключения (гэп, выходные) только убавляют ячейку
    assert (y["mnozhitel_min"].dropna() > 0).all() and (y["n_strok"] > 0).all()


def test_tablicy_ne_pustye():
    for p in OUT.glob("*_V.csv"):
        assert not pd.read_csv(p).empty, p.name


# ---- свод реестров -------------------------------------------------------------------------------------------------------------------------------
def test_svod_list_k17v_otchet_V_umolchanie_svod_ne_menyalos(tmp_path):
    assert SV.LISTY_ITOG17V[-1] == ("k17v", "krug_17", "K20V") and SV.LISTY_ITOG17V[:-1] == SV.LISTY_ITOG16A and SV.svod.__defaults__[1] == SV.LISTY_ITOG16B
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_17"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2], krug=17, kartochka="K20V", pravilo=["G17v_sloj", "G17v_k"], gorizont=[1, 1], period=["full", "full"], m17=[0.29, 0.292], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2], krug=17, pravilo=sp["pravilo"], vid=["основное", "контроль"], period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k17v.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k17v.csv", index=False)
    k = SV.LISTY_ITOG17V[-1:]
    (d / "OTCHET.md").write_text("не отчёт листа", encoding="utf-8")
    assert SV.svod(tmp_path, k) == {"k17v": "нет файлов"}  # лист ждёт именно OTCHET_V.md
    (d / "OTCHET_V.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k) == {"k17v": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k) == {"k17v": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok


def test_reestr_popytki_otkrytiya_vidy_i_bez_g7d(tmp_path):
    from models_v2.gl3v.gibrid import krug1 as K1
    pe = pd.DataFrame(dict(h=[5], pul=["urezannyj"], srez=["2017_2025"], ryad=["G17v_sloj"], m17=[0.5]))
    rz = pd.DataFrame(dict(pravilo=["G7d", "G16d", "G17v_sloj", "G17v", "G17v_k"], h=5, period="full", m17=[0.56, 0.55, 0.56, 0.55, 0.57]))
    pop, otk = T.popytki_otkrytiya({"REZ_V": rz, "PERIOD_2026_V": pe}, K1.REG)
    assert set(pop["kartochka"]) == {"K20V"} and set(pop["krug"]) == {17} and set(pop["pravilo"]) == {"G17v_sloj", "G17v_k", "G17v_sloj_urez_pul"}  # Г7д, Г16д, Г17в повторно не считаются
    assert dict(zip(otk["pravilo"], otk["vid"])) == {"G17v_sloj": "основное", "G17v_k": "контроль", "G17v_sloj_urez_pul": "основное"} and set(otk["krug"]) == {17}
