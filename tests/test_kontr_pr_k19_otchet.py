"""K19, G5: сценарий отчёта — ширина строк таблиц ≤ 60, три числа по придуманным csv, свод открытий, данные ворот не читаются, мутант «N в поправке = 1».
Всё — на придуманных csv во временном каталоге."""
import builtins
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import dsr, krug, mera, otchet, otchet_tablica as T

KL6 = krug.KL6
DSR = dsr.dsr                       # настоящая функция: ожидания считаются ею, даже когда в отчёте она подменена мутантом


def shest(sharpe, dox=3.0, prosadka=5.0, pribyl=55.0, eksp=4.0, sdelok=2.0):
    return {"sharpe_izbytochnyj": sharpe, "dohodnost_pct": dox, "prosadka_pct": prosadka, "pribylnyh_pct": pribyl, "ekspoziciya_pct": eksp, "sdelok_v_god": sdelok}


def row(vid, isp, s1, s2, malo=False, period="27.03.2015-30.12.2021", popytka=1):
    a, b = shest(s1), shest(s2)
    ot, m, pl, ml = mera.ocenka(a, b, 10 if malo else 100, 100)
    r = {"variant": vid, "ispolnenie": isp, "period_pokazatelej": period}
    r.update({f"S1_{k}": a[k] for k in KL6})
    r.update({f"S2_{k}": b[k] for k in KL6})
    r.update({f"otst_{s}_{krug.KORO[x]}": ot[(s, x)] for s in ("S1", "S2") for x in krug.KL4})
    r.update({"mera": m, "planka": pl, "malo_sdelok": int(ml), "korrelyaciya": 0.5, "sdelok_vsego_S1": 100, "sdelok_vsego_S2": 100,
              "sr_sdelka_do_pct_S1": 0.1, "sr_sdelka_posle_pct_S1": 0.05, "sr_sdelka_do_pct_S2": 0.1, "sr_sdelka_posle_pct_S2": 0.05,
              "popytka": popytka, "hesh_varianta": "x"})
    return r


def pisat(kat, imya, stroki):
    pd.DataFrame(stroki).to_csv(Path(kat) / f"{imya}.csv", index=False)


def momenty(vid, s_sh, opr="s_dividendami", t=1000, g3=-0.5, g4=5.0):
    return [{"variant": vid, "ispolnenie": isp, "strategiya": s, "opredelenie": opr, "dnej": t, "srednee": 0.0, "std": 0.01, "asimmetriya": g3,
             "ekscess": g4, "sharpe_dnevnoj": dsr.dnevnoj(sh)} for isp in ("zakrytie_t", "otkrytie_t1") for s, sh in zip(("S1", "S2"), s_sh)]


def poloviny(vid):
    return [{"variant": vid, "ispolnenie": isp, "strategiya": s, "period": p, "dnej": 500, "sharpe_izbytochnyj": sh, "tip": "polovina"}
            for isp in ("zakrytie_t", "otkrytie_t1") for s in ("S1", "S2") for p, sh in (("p1_2015-03-27_2018-12-28", 0.9), ("p2_2019-01-03_2021-12-30", 0.6))]


def sdvigi():
    st = [{"parametr": "окно", "znachenie": 50, "bazovoe": 1, "ispolnenie": isp, "b_vypolneno": 1} for isp in ("zakrytie_t", "otkrytie_t1")]
    for i in range(7):
        ok = int(i < 3)
        st += [{"parametr": "окно", "znachenie": 100 + i, "bazovoe": 0, "ispolnenie": isp, "b_vypolneno": ok} for isp in ("zakrytie_t", "otkrytie_t1")]
    return st


@pytest.fixture
def kat(tmp_path):
    """Круг 1 (старый, 3 варианта, без дивидендов; C08 в нём), круг 2 (новый, парный: X1, X2 — открыты? X1 открыт, X2 нет, X3 мало сделок), реестр C08, X1."""
    k = tmp_path / "pravila"
    k.mkdir()
    pisat(k, "KRUG_1", [row(v, i, a, b, popytka=n) for n, (v, a, b) in enumerate((("C08", 0.8, 0.7), ("C09", 0.3, 0.2)), 1)
                        for i in ("zakrytie_t", "otkrytie_t1")])
    pisat(k, "KRUG_2", [row("X1", i, 1.2, 1.1) for i in ("zakrytie_t", "otkrytie_t1")] + [row("X2", i, 0.9, 0.8) for i in ("zakrytie_t", "otkrytie_t1")]
         + [row("X3", i, 2.0, 2.0, malo=True) for i in ("zakrytie_t", "otkrytie_t1")] + [row("X4", i, 0.1, 0.0) for i in ("zakrytie_t", "otkrytie_t1")])
    pisat(k, "KRUG_2_bezdiv", [row(v, i, a, b) for v, a, b in (("X1", 1.0, 0.9), ("X2", 0.7, 0.6)) for i in ("zakrytie_t", "otkrytie_t1")])
    pisat(k, "KRUG_2_poloviny", poloviny("X1") + poloviny("X2"))
    pisat(k, "KRUG_2_momenty", momenty("X1", (1.2, 1.1)) + momenty("X1", (1.0, 0.9), "bez_dividendov") + momenty("X2", (0.9, 0.8)))
    pisat(k, "VOROTA_REESTR", [{"variant": "C08", "vremya": "2026-12-05T17:32:23+0300", "sha_koda": "a", "sha_dannyh": "b"},
                               {"variant": "X1", "vremya": "2026-12-07T10:00:00+0300", "sha_koda": "a", "sha_dannyh": "b"}])
    pisat(k, "VOROTA_C08", [row("C08", i, -0.48, -0.52, period="03.01.2022-03.02.2026") for i in ("zakrytie_t", "otkrytie_t1")])
    pisat(k, "VOROTA_X1", [row("X1", i, 0.6, -0.1, period="03.01.2022-03.02.2026") for i in ("zakrytie_t", "otkrytie_t1")])
    pisat(k, "VOROTA_X1_bezdiv", [row("X1", i, 0.5, -0.2, period="03.01.2022-03.02.2026") for i in ("zakrytie_t", "otkrytie_t1")])
    pisat(k, "VOROTA_X1_momenty", momenty("X1", (0.6, -0.1), t=1010, g3=-0.2, g4=4.0) + momenty("X1", (0.5, -0.2), "bez_dividendov", t=1010))
    pisat(k, "USTOJCHIVOST_X1_sdvig", sdvigi())
    pisat(k, "SEMEJSTVA_OTCHETA", [{"variant": v, "semejstvo_otcheta": s} for v, s in (("C08", "S"), ("C09", "S"), ("X1", "X"), ("X2", "X"), ("X3", "X"), ("X4", "X"))])
    return k


def zapustit(kat, out, krug_n=2):
    assert otchet.main(["--krug", str(krug_n), "--out", str(out), "--vhod", str(kat)]) == 0
    return (Path(out) / f"OTCHET_{krug_n}.md").read_text(encoding="utf-8"), pd.read_csv(Path(out) / "SVOD_OTKRYTIJ.csv")


def test_shirina_strok_tablic_ne_bolshe_60(kat, tmp_path):
    tekst, _ = zapustit(kat, tmp_path / "o")
    v_bloke, dlinnye = False, []
    for ln in tekst.splitlines():
        if ln.startswith("```"):
            v_bloke = not v_bloke
        elif v_bloke:
            dlinnye.append(len(ln))
    assert dlinnye and max(dlinnye) <= 60
    assert "X1" in tekst and "X3" in tekst and "(г) Шарп половин" in tekst and "(д) сохраняют (б): 3 из 7 сдвигов" in tekst
    assert "без див.: Шарп" in tekst and "след. бар: Шарп" in tekst
    assert "мало" in tekst                                                               # X3 — «мало сделок», одной строкой
    assert "выборка отбора" in tekst and "отложенная выборка не открывалась" in tekst
    with pytest.raises(ValueError):
        T.blokom(["x" * 61])                                                              # слишком длинная строка — ошибка, не обрезка


def test_blok_varianta_otkrytyj_i_neotkrytyj_pokazyvayut_vyborki(kat, tmp_path):
    tekst, _ = zapustit(kat, tmp_path / "o")
    blok_x1 = tekst[tekst.index("X1  открыт"):]
    blok_x1 = blok_x1[:blok_x1.index("```", 3)]
    # K20: строка — разработка, основной период, 2022–2025 (у файла ворот без срезов, как у фикстуры, 2022–2025 нет — «—»); S1 и S2 — отдельными таблицами
    assert re.search(r"Шарп\s+1\.20\s+0\.60\s+—", blok_x1) and re.search(r"Шарп\s+1\.10\s+-0\.10\s+—", blok_x1)
    blok_x2 = tekst[tekst.index("X2  не открыт"):]
    blok_x2 = blok_x2[:blok_x2.index("```", 3)]
    assert re.search(r"Шарп\s+0\.90\s+—\s+—", blok_x2) and re.search(r"Шарп\s+0\.80\s+—\s+—", blok_x2) and "(д) сдвиги: не считалось" in blok_x2
    assert "X4" not in blok_x1 and "X4" in tekst[tekst.index("Остальные"):]                # X4 не прошёл (б): одной строкой


def test_tri_chisla_popytki_otkrytiya_258(kat, tmp_path):
    tekst, _ = zapustit(kat, tmp_path / "o")
    assert "258 попыток К-014 на 2022–2025" in tekst
    assert re.search(r"\n\s+1\s+4\s+4\n\s+2\s+8\s+12\n", tekst)                           # попыток в круге и нарастающим итогом
    assert "открытий: 2 (нарастающим итогом)" in tekst and "№1 C08" in tekst and "№2 X1" in tekst
    assert "N = попыток 12; N = открытий 2" in tekst
    # знак: C08 (+, +) → (−, −): S1 и S2 не совпали; X1 (+, +) → (+, −): S1 совпал, S2 нет → S1 1 из 2, S2 0 из 2, оба 0 из 2
    assert "S1: 1 из 2; S2: 0 из 2; оба: 0 из 2" in tekst


def pryamoj_dsr(kat):
    d = otchet.Dannye(kat)
    V = dsr.dispersiya_sharpov(otchet.sharpy_popytok(d))
    return d, V


def proverka_dsr_x1(kat, N_popytok=12, N_otkr=2):
    """DSR лучшего открытого (X1: min Шарпов на воротах −0,1 выше C08: −0,52) считается независимо от кода отчёта; True — совпало."""
    d, V = pryamoj_dsr(kat)
    vid, rows = otchet.dsr_luchshego(d, True, N_popytok, N_otkr, V)
    sr = [dsr.dnevnoj(0.6), dsr.dnevnoj(-0.1)]
    ozhid = [(DSR(x, 1010, -0.2, 4.0, V, N_popytok), DSR(x, 1010, -0.2, 4.0, V, N_otkr)) for x in sr]
    return vid == "X1" and all(r[5] == pytest.approx(o[0], abs=1e-12) and r[6] == pytest.approx(o[1], abs=1e-12) for r, o in zip(rows, ozhid))


def test_dsr_luchshego_i_V_po_vsem_popytkam(kat, tmp_path):
    assert proverka_dsr_x1(kat)
    d, V = pryamoj_dsr(kat)
    vse = np.r_[[r for n in d.nomera for r in d.krugi[n]["S1_sharpe_izbytochnyj"]], [r for n in d.nomera for r in d.krugi[n]["S2_sharpe_izbytochnyj"]]]
    assert len(vse) == 2 * 12 and V == pytest.approx(np.var(vse / math.sqrt(252), ddof=1), rel=1e-12)
    tekst, _ = zapustit(kat, tmp_path / "o")
    assert "DSR лучшего открытого на 2022–2026: X1" in tekst and "DSR лучшего открытого на разработке: X1" in tekst


def test_mutant_N_v_popravke_ravno_1_pojman(kat, monkeypatch):
    assert proverka_dsr_x1(kat)
    monkeypatch.setattr(dsr, "dsr", lambda sr, t, g3, g4, V, n: DSR(sr, t, g3, g4, V, 1))        # мутант: N в поправке = 1
    assert not proverka_dsr_x1(kat)


def test_c08_normalnoe_priblizhenie_s_pometkoj(kat, tmp_path):
    k2 = tmp_path / "t"
    k2.mkdir()
    for p in kat.glob("*.csv"):
        (k2 / p.name).write_bytes(p.read_bytes())
    reestr = pd.read_csv(k2 / "VOROTA_REESTR.csv")
    reestr[reestr["variant"] == "C08"].to_csv(k2 / "VOROTA_REESTR.csv", index=False)               # открыт только C08: нет файла `_momenty`
    d = otchet.Dannye(k2)
    V = dsr.dispersiya_sharpov(otchet.sharpy_popytok(d))
    vid, rows = otchet.dsr_luchshego(d, True, 12, 1, V)
    assert vid == "C08" and all(r[7] for r in rows)
    sr, t = dsr.dnevnoj(-0.48), otchet.VOROTA_DNEJ
    assert rows[0][2] == t and rows[0][3] == 0.0 and rows[0][4] == 3.0
    assert rows[0][5] == pytest.approx(DSR(sr, t, 0.0, 3.0, V, 12), abs=1e-12)
    tekst, svod = zapustit(k2, tmp_path / "o2")
    assert "нормальное приближение" in tekst
    assert "ворота без дивидендов" in svod.iloc[0]["primechanie"] and svod.iloc[0]["opredelenie_vorot"] == "bez_dividendov"


def test_svod_otkrytij(kat, tmp_path):
    _, svod = zapustit(kat, tmp_path / "o")
    assert list(svod["variant"]) == ["C08", "X1"] and list(svod.columns) == otchet.KOLONKI_SVODA
    c, x = svod.iloc[0], svod.iloc[1]
    assert c["krug_razrabotki"] == 1 and c["opredelenie_razrabotki"] == "bez_dividendov" and c["znak_oba_sovpali"] == 0
    assert x["krug_razrabotki"] == 2 and x["opredelenie_razrabotki"] == "s_dividendami" and x["opredelenie_vorot"] == "s_dividendami"
    assert (x["S1_sharpe_razr"], x["S2_sharpe_razr"], x["S1_sharpe_vorota"], x["S2_sharpe_vorota"]) == (1.2, 1.1, 0.6, -0.1)
    assert (x["znak_S1_sovpal"], x["znak_S2_sovpal"], x["znak_oba_sovpali"]) == (1, 0, 0)
    assert x["mera_vorota"] > 0 and x["planka_razr"] == 2 and x["planka_vorota"] == 0


def test_otchet_ne_chitaet_dannye_vorot(kat, tmp_path, monkeypatch):
    """Каталог данных ворот лежит рядом, в нём подложен файл; сценарий не открывает ни одного пути из `out/pravila/vorota`; прямая попытка — отказ."""
    yad = tmp_path / "moex_volatility" / "kontr" / "out" / "pravila" / "vorota"
    yad.mkdir(parents=True)
    (yad / "bars_1d.parquet").write_bytes(b"yad")
    otkryto = []
    ish = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: otkryto.append(str(f)) or ish(f, *a, **k))
    ish_read = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda f, *a, **k: otkryto.append(str(f)) or ish_read(f, *a, **k))
    zapustit(kat, tmp_path / "o")
    assert otkryto and not [p for p in otkryto if re.search(r"out[/\\]pravila[/\\]vorota", p)]
    with pytest.raises(PermissionError):
        otchet.Vhod(yad).csv("bars_1d")
    with pytest.raises(PermissionError):
        otchet.Dannye(yad)
