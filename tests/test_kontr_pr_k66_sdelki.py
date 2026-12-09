"""K66: подробные сделки основной пары на синтетике — тождество дневных рядов, поля сделок, оборот первого бара дня ВХОДА; мутанты (потерянная сделка, неверный вес, оборот дня выхода / всего дня).
Только синтетика (мир K65); открытый период и `out/pravila/vorota/` не читаются."""
import numpy as np
import pytest

import kontr_pr_k65 as K
import kontr_pr_k66 as T
from moex_volatility.kontr.pravila import para_paket_sdelki as sd, vnutridnevnye as vn

SUTKI, MIN = vn.SUTKI, 60 * 10 ** 9


def proverit_tozhdestvo(ch, tmp_path):
    sd.sverit_ryady(ch, K.BUM3, T.ryady_csv(tmp_path / "r.csv"), "osnovnoj", T.schet()[1])


def test_tozhdestvo_ryadov_iz_sdelok():
    import tempfile
    from pathlib import Path
    proverit_tozhdestvo(T.chleny(), Path(tempfile.mkdtemp()))


def test_mutant_poteryana_sdelka(tmp_path):
    """Подложенная ошибка: из сделок члена потеряна одна — ряд из сделок не совпадает с рядами пары, проверка обязана отказать."""
    ch = T.chleny()
    ch[0]["sdelki"]["AFLT"].pop(0)
    with pytest.raises(sd.Rashozhdenie, match="не совпал"):
        proverit_tozhdestvo(ch, tmp_path)


def test_mutant_neverny_ves(tmp_path):
    """Подложенная ошибка: вес дневного члена в сборке 1,4 заменён на 1,5 — тождество обязано нарушиться."""
    ch = T.chleny()
    next(m for m in ch if m["c"].variant.id == "AY06")["ves"] = 1.5
    with pytest.raises(sd.Rashozhdenie):
        proverit_tozhdestvo(ch, tmp_path)


def test_mutant_perepyutan_znak_dnya(tmp_path):
    """Подложенная ошибка: результат дня одной сделки с обратным знаком."""
    ch = T.chleny()
    x = ch[0]["sdelki"]["SBER"][3]
    x["vals"] = -x["vals"]
    with pytest.raises(sd.Rashozhdenie):
        proverit_tozhdestvo(ch, tmp_path)


def test_sostav_i_vesa_sdelok():
    ch = T.chleny()
    assert [m["c"].metka() for m in ch] == ["BF02:S1", "AY06:S1", "BF02:S2", "AY06:S2"]
    for m in ch:
        for t, sp in m["sdelki"].items():
            for x in sp:
                if m["c"].variant.id == "AY06":
                    assert x["ves"] == pytest.approx(1.4) and x["storona"] == 1 and x["t_vhoda"] == ""          # дневной: вес члена × позиция, только длинные, времени нет
                else:
                    koef = {"S1": 1.1 * 2.6, "S2": 1.23 * 2.2}[m["sid"]]
                    assert x["ves"] == pytest.approx(koef) or x["ves"] == pytest.approx(koef * 0.5)                # × множитель после убыточных дней 0,5
                    assert x["t_vhoda"] and x["nochej"] == 0 and x["d_vhoda"] == x["d_vyhoda"] and x["prichina"] in ("цель", "время")
                if x["zakryta"]:          # закрытая в периоде сделка: итог = сумма вкладов по дням (у сделки, идущей за конец периода, итог движка включает бары после него — на синтетике они есть)
                    assert x["gross"] == pytest.approx(m["ves"] * x["vals"][:, 2].sum(), abs=1e-12) and x["kom"] == pytest.approx(m["ves"] * x["vals"][:, 1].sum(), abs=1e-12)
    assert any(x["storona"] < 0 for m in ch for sp in m["sdelki"].values() for x in sp), "на синтетике нет коротких сделок"
    assert any(x["nochej"] > 0 for m in ch for sp in m["sdelki"].values() for x in sp), "на синтетике нет сделок с ночами"


def test_ceny_i_vremena_sdelok():
    ist, ch = K.ist_mira(), T.chleny()
    for m in ch:
        for t, sp in m["sdelki"].items():
            vh = ist.ryad("10m", "osnovnaya", t, True, "fajl")
            bary = {(int(vh.t[i] // SUTKI), int(vh.t[i] % SUTKI) // MIN): i for i in range(vh.n)}
            vd = ist.ryad("1d", "osnovnaya", t, True, "osnovnaya")
            den = {str(np.datetime64(int(vd.t[i]) // SUTKI, "D")): i for i in range(vd.n)}
            for x in sp:
                if m["c"].variant.id == "BF02":
                    h, mm = map(int, x["t_vhoda"].split(":"))
                    assert vh.o[bary[(int(x["d64"].astype("datetime64[D]").astype(np.int64)), h * 60 + mm)]] == x["p_vhoda"]
                else:                                                  # дневной член сборки: исполнение `zakrytie_t` — по закрытию дня входа и дня выхода
                    assert vd.c[den[x["d_vhoda"]]] == x["p_vhoda"] and (x["ix"] is None or vd.c[den[x["d_vyhoda"]]] == x["p_vyhoda"])
                    assert x["prichina"] in ("время", "иное", "не закрыта")


def _pervyj_bar(t):
    vh = K.ist_mira().ryad("10m", "osnovnaya", t, False, "fajl")
    dni = vh.t // SUTKI
    u, i = np.unique(dni, return_index=True)
    return dict(zip(u.tolist(), (vh.craw[i] * vh.v[i]).tolist())), vh


def proverit_oborot(ch):
    """Оборот каждой сделки = закрытие без поправки × объём ПЕРВОГО бара основной сессии дня ВХОДА (независимый счёт по сырым барам)."""
    for m in ch:
        for t, sp in m["sdelki"].items():
            ob, _ = _pervyj_bar(t)
            for x in sp:
                assert x["V"] == pytest.approx(ob[int(x["d64"].astype("datetime64[D]").astype(np.int64))], rel=1e-12)


def test_oborot_pervogo_bara_dnya_vhoda():
    proverit_oborot(T.chleny())


def _mutant_oborota(ch, kak):
    for m in ch:
        for t, sp in m["sdelki"].items():
            ob, vh = _pervyj_bar(t)
            dni = vh.t // SUTKI
            for x in sp:
                if kak == "vyhod" and x["ix"] is not None:                         # оборот первого бара дня выхода
                    x["V"] = ob[int(x["dx64"].astype("datetime64[D]").astype(np.int64))]
                elif kak == "ves_den":                                           # оборот всего дня входа
                    dd = int(x["d64"].astype("datetime64[D]").astype(np.int64))
                    x["V"] = float((vh.craw * vh.v)[dni == dd].sum())


@pytest.mark.parametrize("kak", ["vyhod", "ves_den"])
def test_mutant_oborot_ne_togo_dnya(kak):
    """Подложенная ошибка: оборот дня выхода либо всего дня вместо первого бара дня входа — проверка обязана упасть."""
    ch = T.chleny()
    _mutant_oborota(ch, kak)
    with pytest.raises(AssertionError):
        proverit_oborot(ch)


def test_oborot_dobavlyaetsya_funkciej_modulya():
    ch = T.chleny()
    assert all(x["V"] > 0 for m in ch for sp in m["sdelki"].values() for x in sp)
    assert any(x["d_vhoda"] != x["d_vyhoda"] for m in ch for sp in m["sdelki"].values() for x in sp), "нужны сделки, где день входа ≠ дню выхода"


def test_dni_sdelki_rezhet_po_periodu():
    """Сделка, начатая до периода: в ряды идут только бары [a, b) (известный ответ: два бара в дне, позиция 1 на всех барах)."""
    daty = np.array(["2022-01-03"] * 2 + ["2022-01-04"] * 2 + ["2022-01-05"] * 2, dtype="datetime64[D]")
    g, k, p = np.array([.1, .2, .3, .4, .5, .6]), np.array([.01, 0, 0, 0, 0, .02]), np.array([1.0, 1, 1, 1, 1, 0])
    dt, v = sd._dni_sdelki(daty, 2, 5, np.arange(6), (g, k, p))                   # период — бары 2…4: день 04.01 целиком и первый бар 05.01
    assert list(dt.astype(str)) == ["2022-01-04", "2022-01-05"]
    assert v[0].tolist() == pytest.approx([.7, 0, .7, 1.0, 1.0]) and v[1].tolist() == pytest.approx([.5, 0, .5, 1.0, 1.0])       # у среза в 05.01 один бар: среднее позиции — по барам среза, как `dni_chlena`


def test_csv_stroki_sdelok_polnye():
    df = sd.stroki_sdelok(T.chleny())
    assert list(df.columns) == sd.STOLBCY and len(df) > 20
    assert set(df["storona"]) == {"dlinnaya", "korotkaya"} and (df["oborot_bar1"] > 0).all() and (df["plata_plecho"] == "").all()
    assert (df["data_vhoda"] <= df["data_vyhoda"].where(df["data_vyhoda"] != "", "9999")).all()
