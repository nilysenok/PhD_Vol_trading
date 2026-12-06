"""Ц12б: пакет лучшего варианта при паре отбора, открытой ПРЕЖНИМ кодом (круг 10).
Причина прежней ошибки: сверка «среднее по 17» брала строку реестра, под которой вариант открыт (прежний код, без запрета входа перед отсечкой),
а разработка считалась текущим кодом. Теперь строка разработки — последняя строка пары (текущий код). Синтетика, в сеть тест не ходит."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import luchshij_c as LC  # noqa: E402
import test_c_luchshij as T  # noqa: E402


def _staraya_para(papka):
    """S6: строка реестра прежнего кода (другая разработка), открытие № 9 под ней; последняя строка пары — текущий код (из `postroit`)."""
    cur = [r for r in RE.chitat(papka) if r["strategiya"] == "S6"][0]
    dV = T.sinte_dni(T.pd.bdate_range("2015-01-01", "2021-12-30"), seed=77, drift=0.0002)
    pR = PK.pokazateli(dV, T.STAV, T.DA.OKNA["R"], T.BUM)
    star = {**cur, "sha_koda": "old", "R_mera": PK.mera("S6", pR), **{f"R_{k}": pR[k] for k in RE.POKAZ9}}
    star.pop("nomer", None)
    RE.dopisat(star, papka)
    RE.dopisat({k: v for k, v in cur.items() if k != "nomer"}, papka)       # повтор новым кодом: последняя строка пары
    nomer_star = [r for r in RE.chitat(papka) if r["sha_koda"] == "old"][0]["nomer"]
    nomer_tek = [r for r in RE.chitat(papka) if r["strategiya"] == "S6"][-1]["nomer"]
    put = VO.put_vorot(papka)
    stroki = RE.chitat_csv(put)
    put.unlink()
    for z in stroki:
        if z["strategiya"] == "S6":
            z.update({"nomer_otkrytiya": 9, "nomer": nomer_star, "sha_koda": "old"})
        VO._dopisat_csv(put, VO.KOLONKI, z)
    (Path(papka) / "vorota" / "2").rename(Path(papka) / "vorota" / "9")
    return nomer_star, nomer_tek


def test_para_otbora_staryj_kod_razrabotka_tekushchim_kodom_i_pometka(tmp_path):
    dv = T.postroit(tmp_path)
    nomer_star, nomer_tek = _staraya_para(tmp_path)
    fajly, sverki = T.sobrat(tmp_path, dv)                       # до правки: «РАСХОЖДЕНИЕ» (сверка со строкой прежнего кода)
    assert len(sverki) == 4 and all(x.endswith("— ок") for x in sverki)
    md = " ".join(fajly["luchshij.md"].split())   # проза переносится по словам
    assert f"вариант хэш " in md and f"открытие № 9 (строка реестра {nomer_star}, " in md   # номер строки, под которой открыт
    assert f"разработка — строка реестра {nomer_tek} (повтор текущим кодом)" in md
    assert f"(строка реестра {nomer_star}), код old, БЕЗ дивидендов" in md and "строка vorota" not in md
    assert "Пересчёта-просмотра с дивидендами в `cel/peresch.csv` нет." in md
    assert f"### S6: соседи базы № {nomer_star}" in md           # просмотры устойчивости записаны под строкой открытия


def test_mutaciya_sverka_so_strokoj_starogo_koda_lovitsya(tmp_path, monkeypatch):
    dv = T.postroit(tmp_path)
    _staraya_para(tmp_path)
    import c_otchet as OT
    monkeypatch.setattr(OT, "vybor_otbora", lambda reestr, vorota, s: (None, None))   # подложено: прежний выбор по строке открытия
    with pytest.raises(LC.ErrorSborki, match="РАСХОЖДЕНИЕ"):
        T.sobrat(tmp_path, dv)


def test_peresch_prosmotr_s_div_popadaet_v_paket(tmp_path):
    dv = T.postroit(tmp_path)
    nomer_star, nomer_tek = _staraya_para(tmp_path)
    cur = [r for r in RE.chitat(tmp_path) if r["nomer"] == nomer_tek][0]
    vo = [z for z in RE.chitat_csv(VO.put_vorot(tmp_path)) if z["strategiya"] == "S6"][0]
    pe = {**vo, "nomer": nomer_tek, "hash": f"{cur['hash']}@{cur['sha_koda'][:8]}", "nomer_otkrytiya_bazy": 9}
    pe["V_sharpe_ew"], pe["V_mera"] = 1.03, 1.006
    with open(tmp_path / "peresch.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pe), lineterminator="\n")
        w.writeheader()
        w.writerow(pe)
    md = T.sobrat(tmp_path, dv)[0]["luchshij.md"]
    assert f"`cel/peresch.csv`, строка {nomer_tek}" in md and "Шарп 1,03" in md


def _otkrytie17(papka):
    """S6: открытие № 17 кодом «n17» (не текущим и не из множества открытий 1–16); строка реестра открытия — не последняя строка варианта."""
    nomer_star, nomer_tek = _staraya_para(papka)
    put = VO.put_vorot(papka)
    stroki = RE.chitat_csv(put)
    put.unlink()
    for z in stroki:
        if z["strategiya"] == "S6":
            z.update({"nomer_otkrytiya": 17, "sha_koda": "n17"})
        VO._dopisat_csv(put, VO.KOLONKI, z)
    (Path(papka) / "vorota" / "9").rename(Path(papka) / "vorota" / "17")
    return nomer_star, nomer_tek


def test_otkrytie_17_s_dividendami_i_nomera_otkrytoj_stroki(tmp_path):
    dv = T.postroit(tmp_path)
    nomer_star, nomer_tek = _otkrytie17(tmp_path)
    md = " ".join(T.sobrat(tmp_path, dv)[0]["luchshij.md"].split())
    s6 = md.split("## S6: вариант")[1].split("## Сдвиг параметров")[0]
    assert f"открытие № 17 (строка реестра {nomer_star}), код n17, с дивидендами (вход перед отсечкой запрещён)" in s6
    assert "БЕЗ дивидендов" not in s6 and "Пересчёта-просмотра" not in s6
    assert f"S6 открытие № 17, строка реестра {nomer_star}" in md
    assert f"разработка — строка реестра {nomer_tek} (повтор текущим кодом)" in md


def test_mutaciya_sravnenie_s_tekushchim_sha_koda_lovitsya(tmp_path, monkeypatch):
    dv = T.postroit(tmp_path)
    _otkrytie17(tmp_path)
    import c_otchet as OT
    tek = [r for r in RE.chitat(tmp_path) if r["strategiya"] == "S6"][-1]["sha_koda"]
    monkeypatch.setattr(OT, "bez_dividendov", lambda v, bd: v.get("sha_koda") != tek)   # подложено: прежний признак
    md = " ".join(T.sobrat(tmp_path, dv)[0]["luchshij.md"].split())
    assert "код n17, БЕЗ дивидендов" in md            # мутант даёт ложную подпись; тест выше на ней падает


def test_shirina_zapisannogo_fajla(tmp_path):
    dv = T.postroit(tmp_path)
    _otkrytie17(tmp_path)
    LC.vypolnit(tmp_path, dannye=T.FDannye(), dvizhok=dv, stavka=T.STAV)
    v_bloke = False
    for ln in (tmp_path / "luchshij.md").read_text(encoding="utf-8").split("\n"):
        if ln.startswith("```"):
            v_bloke = not v_bloke
        elif v_bloke:
            assert len(ln) <= 60, ln
        else:
            assert len(ln) <= 100, ln
