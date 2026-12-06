"""K20, G4: отчёт в двух периодах рядом (2022–03.02.2026 основной и 2022–2025), январь–февраль 2026 — отдельной строкой «не для выбора», ширина ≤ 60,
пометки «шкала 252», V по `_momenty` у кругов в календарной шкале. Придуманные csv во временном каталоге (формат — как у настоящих файлов K20)."""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_kontr_pr_k19_otchet import momenty as momenty252, pisat, poloviny, row, sdvigi
from moex_volatility.kontr.pravila import dsr, otchet, srezy

ISP = ("zakrytie_t", "otkrytie_t1")
OTREZOK = {k: 0.0 for k in srezy.KOLONKI_OTREZKA}


def vorota(vid, osn, p25, jan, isp=ISP):
    """Файл ворот нового формата: строка = срез × исполнение; jan — (S1, S2) Шарпы января–февраля 2026 (мера и планка пустые)."""
    out = []
    for srez, (a, b), period in (("osnovnoj", osn, "03.01.2022-03.02.2026"), ("2022_2025", p25, "01.01.2022-31.12.2025"),
                                 ("2026_01_02", jan, "01.01.2026-03.02.2026")):
        for i in isp:
            r = {**row(vid, i, a, b, period=period), "srez": srez}
            if srez == "2026_01_02":
                r.update({k: None for k in srezy.PUSTO_V_2026})
                r.update({"otrezok_dohodnost_pct_S1": 1.5, "otrezok_dohodnost_pct_S2": -0.5, "otrezok_sdelok_S1": 7, "otrezok_sdelok_S2": 6, "otrezok_dnej": 24})
            out.append(r)
    return out


def momenty_vorot(vid, osn, p25, t=1010, g3=-0.2, g4=4.0):
    return ([{**m, "srez": "osnovnoj", "let": 4.093} for m in momenty252(vid, osn, t=t, g3=g3, g4=g4)]
            + [{**m, "srez": "2022_2025", "let": 4.0, "dnej": 1000} for m in momenty252(vid, p25, t=t, g3=g3, g4=g4)])


@pytest.fixture
def kat(tmp_path):
    """Круг 1 (шкала 252: C08 открыт до К-022, ворота в старом формате), круг 2 (календарная шкала, `_momenty` со столбцом `let`):
    X1 и Y1 открыты. У Y1 лучший наименьший Шарп на основном периоде (0,5), у X1 — на январе–феврале 2026 (3,0): выбор по строке 2026 дал бы X1."""
    k = tmp_path / "pravila"
    k.mkdir()
    pisat(k, "KRUG_1", [row(v, i, a, b, popytka=n) for n, (v, a, b) in enumerate((("C08", 0.8, 0.7), ("C09", 0.3, 0.2)), 1) for i in ISP])
    pisat(k, "KRUG_2", [row("X1", i, 1.2, 1.1) for i in ISP] + [row("Y1", i, 1.3, 1.0) for i in ISP] + [row("X2", i, 0.9, 0.8) for i in ISP])
    pisat(k, "KRUG_2_bezdiv", [row(v, i, 1.0, 0.9) for v in ("X1", "Y1") for i in ISP])
    pisat(k, "KRUG_2_poloviny", poloviny("X1") + poloviny("Y1"))
    mom = [{**m, "let": 6.768, "sharpe_dnevnoj": 0.0777 + 0.001 * n} for n, m in enumerate(momenty252("X1", (1.2, 1.1)) + momenty252("Y1", (1.3, 1.0))
                                                                                        + momenty252("X2", (0.9, 0.8)))]
    pisat(k, "KRUG_2_momenty", mom)
    pisat(k, "VOROTA_REESTR", [{"variant": v, "vremya": f"2026-12-0{n}T10:00:00+0300", "sha_koda": "a", "sha_dannyh": "b"} for n, v in ((5, "C08"), (7, "X1"), (8, "Y1"))])
    pisat(k, "VOROTA_C08", [row("C08", i, -0.48, -0.52, period="03.01.2022-03.02.2026") for i in ISP])
    pisat(k, "VOROTA_X1", vorota("X1", (0.1, 0.2), (0.15, 0.25), (3.0, 3.0)))
    pisat(k, "VOROTA_Y1", vorota("Y1", (0.5, 0.6), (0.7, 0.8), (-1.0, -1.0)))
    pisat(k, "VOROTA_X1_bezdiv", vorota("X1", (0.0, 0.1), (0.05, 0.15), (2.0, 2.0)))
    pisat(k, "VOROTA_Y1_bezdiv", vorota("Y1", (0.4, 0.5), (0.6, 0.7), (-1.0, -1.0)))
    pisat(k, "VOROTA_X1_momenty", momenty_vorot("X1", (0.1, 0.2), (0.15, 0.25)))
    pisat(k, "VOROTA_Y1_momenty", momenty_vorot("Y1", (0.5, 0.6), (0.7, 0.8)))
    pisat(k, "USTOJCHIVOST_X1_sdvig", sdvigi())
    pisat(k, "SEMEJSTVA_OTCHETA", [{"variant": v, "semejstvo_otcheta": s} for v, s in (("C08", "S"), ("C09", "S"), ("X1", "X"), ("X2", "X"), ("Y1", "Y"))])
    return k


def zapustit(kat, out, krug=2):
    assert otchet.main(["--krug", str(krug), "--out", str(out), "--vhod", str(kat)]) == 0
    return (Path(out) / f"OTCHET_{krug}.md").read_text(encoding="utf-8"), pd.read_csv(Path(out) / "SVOD_OTKRYTIJ.csv")


def blok(tekst, nachalo):
    b = tekst[tekst.index(nachalo):]
    return b[:b.index("```", 3)]


def test_dva_perioda_ryadom_i_stroka_2026_ne_dlya_vybora(kat, tmp_path):
    tekst, _ = zapustit(kat, tmp_path / "o")
    b = blok(tekst, "Y1  открыт")
    assert "осн.=2022-03.02.2026" in b and "22-25=2022-2025" in b
    assert re.search(r"Шарп\s+1\.30\s+0\.50\s+0\.70\n", b) and re.search(r"Шарп\s+1\.00\s+0\.60\s+0\.80\n", b)       # S1, S2: разработка, основной, 2022–2025
    assert re.search(r"мера, %\s+\S+\s+\S+\s+\S+\nпланка\s+\S+\s+\S+\s+\S+", b)                                       # мера и планка — у обоих периодов
    assert len(re.findall(r"Отст\. Шарп, %", b)) == 2 and len(re.findall(r"Сделок в год", b)) == 3        # S1, S2 и таблица января–февраля 2026
    assert "янв.–фев. 2026 (не для выбора)" in b and re.search(r"За отрезок, %\s+1\.50\s+-0\.50", blok(tekst, "X1  открыт"))
    j = b[b.index("янв.–фев. 2026"):]
    assert "мера" not in j.split("(г)")[0] and "планка" not in j.split("(г)")[0]                                   # у января–февраля меры и планки нет


def test_shirina_strok_60_i_pometki_shkaly_252(kat, tmp_path):
    tekst, svod = zapustit(kat, tmp_path / "o")
    v_bloke, dl = False, []
    for ln in tekst.splitlines():
        if ln.startswith("```"):
            v_bloke = not v_bloke
        elif v_bloke:
            dl.append(len(ln))
    assert dl and max(dl) <= 60
    assert "шкала 252" not in blok(tekst, "Y1  открыт").splitlines()[0]
    tekst1, _ = zapustit(kat, tmp_path / "o1", krug=1)                                                             # круг 1 — шкала 252; C08 открыт до К-022
    assert "C08  открыт; шкала 252: разр., ворота" in tekst1 and "2022-2025: нет среза (открыт до К-022)" in tekst1
    assert "янв.–фев. 2026 (не для выбора): нет среза" in tekst1
    tekst, svod = zapustit(kat, tmp_path / "o")
    assert list(svod.columns) == otchet.KOLONKI_SVODA
    c, x, y = svod.iloc[0], svod.iloc[1], svod.iloc[2]
    assert (c["shkala_razr"], c["shkala_vorota"]) == ("252", "252") and (x["shkala_razr"], x["shkala_vorota"]) == ("kalendarnaya", "kalendarnaya")
    assert "2022–2025: нет среза (открыт до К-022)" in c["primechanie"] and pd.isna(c["S1_sharpe_2022_2025"])
    assert (y["S1_sharpe_2022_2025"], y["S2_sharpe_2022_2025"]) == (0.7, 0.8) and (y["S1_sharpe_vorota"], y["S2_sharpe_vorota"]) == (0.5, 0.6)


def luchshij_ok(kat):
    d = otchet.Dannye(kat)
    return otchet.luchshij(d, True)[0] == "Y1"


def test_luchshij_po_osnovnomu_periodu_a_ne_po_2026_mutant_pojman(kat, monkeypatch):
    assert luchshij_ok(kat)                                   # Y1: min(0,5; 0,6) = 0,5 > X1: 0,1; по строке января–февраля 2026 выбрал бы X1 (3,0 против −1,0)
    ish = otchet.Dannye.vorota
    monkeypatch.setattr(otchet.Dannye, "vorota", lambda self, vid, isp=otchet.ZAKRYTIE, suf="", srez=otchet.OSNOVNOJ: ish(self, vid, isp, suf, otchet.JAN_FEV_2026))
    assert not luchshij_ok(kat)                               # мутант «лучший выбран по строке 2026» пойман


def test_dsr_ryadom_dlya_2022_2025_i_c08_bez_sreza(kat, tmp_path):
    d = otchet.Dannye(kat)
    V = dsr.dispersiya_sharpov(otchet.sharpy_popytok(d))
    vid, osn = otchet.dsr_luchshego(d, True, 15, 3, V)
    _, p25 = otchet.dsr_luchshego(d, True, 15, 3, V, otchet.DO_2025)
    assert vid == "Y1"
    for rows, (sr, t) in ((osn, ((0.5, 0.6), 1010)), (p25, ((0.7, 0.8), 1000))):
        for r, x in zip(rows, sr):
            assert r[1] == pytest.approx(dsr.dnevnoj(x), rel=1e-12) and r[2] == t
            assert r[5] == pytest.approx(dsr.dsr(dsr.dnevnoj(x), t, -0.2, 4.0, V, 15), abs=1e-12)
    tekst, _ = zapustit(kat, tmp_path / "o")
    assert "DSR того же лучшего на 2022–2025 (рядом): Y1" in tekst and "DSR лучшего открытого на 2022–2026: Y1" in tekst
    d2 = otchet.Dannye(kat)
    assert otchet.dsr_luchshego(d2, True, 15, 3, V, otchet.DO_2025)[1] and otchet.Dannye.vorota(d2, "C08", srez=otchet.DO_2025) is None


def test_V_kalendarnogo_kruga_iz_momentov_a_kruga_252_iz_godovogo_sharpe(kat):
    d = otchet.Dannye(kat)
    assert (d.shkala_kruga(1), d.shkala_kruga(2)) == ("252", "kalendarnaya")
    m = pd.read_csv(kat / "KRUG_2_momenty.csv")
    k1, k2 = pd.read_csv(kat / "KRUG_1.csv"), pd.read_csv(kat / "KRUG_2.csv")
    ozh = np.r_[k1["S1_sharpe_izbytochnyj"], k1["S2_sharpe_izbytochnyj"]] / math.sqrt(252)               # круг 1 — шкала 252: годовой / √252
    ozh = np.r_[ozh, m[m["opredelenie"] == "s_dividendami"]["sharpe_dnevnoj"].values]                    # круг 2 — из `_momenty`
    assert otchet.sharpy_popytok(d) == pytest.approx(ozh, rel=1e-12)
    ne_tak = np.r_[k1["S1_sharpe_izbytochnyj"], k1["S2_sharpe_izbytochnyj"], k2["S1_sharpe_izbytochnyj"], k2["S2_sharpe_izbytochnyj"]] / math.sqrt(252)
    assert not np.allclose(np.sort(otchet.sharpy_popytok(d)), np.sort(ne_tak))                           # годовой / √252 у календарного круга дал бы другое
