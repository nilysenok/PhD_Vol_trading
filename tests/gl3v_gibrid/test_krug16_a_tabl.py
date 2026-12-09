"""Круг 16, часть А (Z29, К19): таблицы. Правило принятия (К08–К17, без смягчения) на известных ответах — слой Дс и Др отдельно поверх своей основы; строки «было / стало» (флаг известности Дс, слагаемое Др);
реестры: первая строка листа — просмотр дирижёра 09.12 (25 строк h5, вклад full 0,00286, тест 2019 0,01166, вид «просмотр до карточки»); свод реестров принимает лист k16a с `OTCHET_A.md`, умолчание `svod` не менялось (тест части Б)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug1 as K1, krug16_a_tabl as T, svod_reestrov as SV


def rez(base: dict, pravki: dict | None = None) -> pd.DataFrame:
    """REZ: М17 по (вариант, h, срез); `base` — {вариант: (full, T2019)}, одинаково на трёх горизонтах; `pravki` — {(вариант, h, срез): значение} поверх."""
    rows = [dict(pravilo=v, h=h, period=per, m17=m[0 if per == "full" else 1]) for v, m in base.items() for h in (1, 5, 22) for per in ("full", "T2019")]
    d = pd.DataFrame(rows)
    for (v, h, per), x in (pravki or {}).items():
        d.loc[(d["pravilo"] == v) & (d["h"] == h) & (d["period"] == per), "m17"] = x
    return d


BASE = {"G7d": (0.50, 0.40), "G16d": (0.49, 0.39), "G16d_k": (0.51, 0.41), "G16r": (0.48, 0.38), "G16r_k": (0.50, 0.40), "G7d_dr": (0.49, 0.39)}
IZM = {(L, h): True for L in T.SLOI for h in (1, 5, 22)}


def test_prinyatie_sloj_nizhe_osnovy_full_ne_vyshe_t2019_kontrol_bez_vyigrysha():
    pr = T.prinyatie(rez(BASE), IZM)
    assert pr["Ds"]["prinyat"] and pr["Dr"]["prinyat"] and pr["Dr_g7d"]["prinyat"] and "контроль без выигрыша" in pr["Dr"]["prichina"]


def test_prinyatie_ne_prinyat_pri_lyuboj_iz_treh_prichin():
    full = T.prinyatie(rez(BASE, {("G16r", 22, "full"): 0.49}), IZM)["Dr"]  # на full не ниже основы (Г16д = 0,49)
    t19 = T.prinyatie(rez(BASE, {("G16r", 5, "T2019"): 0.390001}), IZM)["Dr"]  # на т2019 выше основы
    kon = T.prinyatie(rez(BASE, {("G16r_k", 1, "full"): 0.485}), IZM)["Dr"]  # контроль дал выигрыш (ниже основы 0,49)
    assert not full["prinyat"] and "на full не ниже основы: h22" in full["prichina"]
    assert not t19["prinyat"] and "на т2019 выше основы: h5" in t19["prichina"]
    assert not kon["prinyat"] and "контроль дал выигрыш: h1" in kon["prichina"]
    assert T.prinyatie(rez(BASE, {("G16r", 5, "T2019"): 0.39 + 1e-13}), IZM)["Dr"]["prinyat"]  # допуск 1e-12


def test_prinyatie_pustoj_sloj_na_gorizonte_ne_uchityvaetsya_i_vse_pusto_ne_prinyato():
    izm = IZM | {("Dr", 1): False}
    assert T.prinyatie(rez(BASE, {("G16r", 1, "full"): 0.49}), izm)["Dr"]["prinyat"]  # h1 пуст — не мешает
    pust = T.prinyatie(rez(BASE), {k: False for k in IZM})
    assert not pust["Ds"]["prinyat"] and "слой пуст на всех горизонтах" in pust["Ds"]["prichina"]


def test_stroki_bylo_stalo_flag_ds_i_slagaemoe_dr():
    P = pd.DataFrame(dict(ticker=["A", "A", "B", "B"], date=pd.to_datetime(["2020-01-02"] * 4), tp=pd.to_datetime(["2020-01-03"] * 4), rv=1.0,
                          div_o_gap_tp=[0.0, 0.0, 1.0, 0.0], div_s_gap_tp=[1.0, 0.0, 1.0, 0.0], div_o_g2=[0.0, 0.5, 0.2, 0.0], div_s_g2=[0.3, 0.9, 0.2 + 1e-9, 0.0],
                          dr_g2=[0.0, 0.0, 0.0, 0.4], dr_phat=[0.0, 0.0, 0.0, 0.5], dr_term=[0.0, 0.0, 0.0, 0.2], f_G7d=1.0, f_G16d=[2.0, 1.0, 1.0, 1.0], f_G16r=[2.0, 1.0, 1.0, 1.2]))
    s = T.stroki(P, 5, "full")
    assert s[s["sloj"] == "Дс"]["ticker"].tolist() == ["A", "B"]  # A: флаг; B: g² на строке гэпа изменился на 1e-9 (> 1e-12); строка без гэпа с другим g² — нет
    assert s[s["sloj"] == "Др"]["ticker"].tolist() == ["B"] and float(s[s["sloj"] == "Др"]["f_stalo"].iloc[0]) == 1.2
    np.testing.assert_allclose(s[s["sloj"] == "Дс"]["poteri_bylo"].to_numpy(), [0.0, 0.0])  # rv = f = 1: потеря QLIKE 0


def test_reestr_pervaya_stroka_prosmotr_dirizhera_i_vidy():
    pe = pd.DataFrame(dict(h=[5], pul=["urezannyj"], srez=["2017_2025"], ryad=["G16d"], m17=[0.5]))
    rz = pd.DataFrame(dict(pravilo=["G7d", "G16d", "G16d_k", "G7d_dr"], h=5, period="full", m17=[0.56, 0.55, 0.57, 0.56]))
    pop, otk = T.popytki_otkrytiya({"REZ_A": rz, "PERIOD_2026_A": pe}, K1.REG)
    assert pop["pravilo"].iloc[0].startswith("prosmotr") and pop.iloc[:2][["period", "m17", "gorizont"]].values.tolist() == [["full", 0.00286, 5], ["T2019", 0.01166, 5]]
    assert set(pop["kartochka"]) == {"K19A"} and "G7d" not in set(pop["pravilo"]) and "G16d_urez_pul" in set(pop["pravilo"])
    assert otk["vid"].iloc[0] == "просмотр до карточки" and otk["pravilo"].iloc[0].startswith("prosmotr") and set(otk["krug"]) == {16}
    assert dict(zip(otk["pravilo"][2:], otk["vid"][2:])) == {"G16d": "основное", "G16d_k": "контроль", "G7d_dr": "справочно", "G16d_urez_pul": "основное"}
    assert (np.diff(otk["nakop_chisla_full"].to_numpy()) >= 0).all()  # нарастающий счёт


def test_svod_list_k16a_otchet_A_umolchanie_svod_ne_menyalos(tmp_path):
    assert SV.LISTY_ITOG16A[-1] == ("k16a", "krug_16", "K19A") and SV.LISTY_ITOG16A[:-1] == SV.LISTY_ITOG16B and SV.svod.__defaults__[1] == SV.LISTY_ITOG16B
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_16"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2], krug=16, kartochka="K19A", pravilo=["prosmotr", "G16d"], gorizont=[5, 1], period=["full", "full"], m17=[0.00286, 0.29], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2], krug=16, pravilo=sp["pravilo"], vid=["просмотр до карточки", "основное"], period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k16a.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k16a.csv", index=False)
    k = SV.LISTY_ITOG16A[-1:]
    (d / "OTCHET_B.md").write_text("отчёт части Б — не отчёт листа", encoding="utf-8")
    assert SV.svod(tmp_path, k) == {"k16a": "нет файлов"}  # лист ждёт именно OTCHET_A.md
    (d / "OTCHET_A.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k) == {"k16a": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k) == {"k16a": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok
