"""Пакет Z26: сравнительная таблица цепочек С (кандидат) и Г7д (основная) — `docs/plany/gibrid/paket/SRAVNENIE_G7d_S.csv`; ничего не отбирает и не меняет прогнозы.

`python3 -m models_v2.gl3v.gibrid.paket_sravn [--check]` — читает ряды кругов 13 и 15 (`G7d_*`, `S_*`), ряды второго периода на пуле 2026 года (`UREZ_*` пакетов — пакеты собираются раньше) и панели круга 7;
пишет таблицу (`--check` — пересчитывает и сверяет с записанной, а М17 — с таблицами пакетов и кругов; rc 0 — всё совпало).
Знак: «разность» = М17(С) − М17(Г7д), минус — С лучше. Попарный тест: d_t = потеря Г7д − потеря С (`metr.d_t(P, f_s, f_g7d)`), плюс — С лучше; p двусторонний — основной (У-08), HLN рядом; Холм — по трём горизонтам среза.
Разделы (`razdel`): shest_chisel (full, т2019; рядом без 2022 и 05.01–03.02.2026), bez_2022, po_godam, po_bumagam (число бумаг, где С лучше), poparno_s_g7d, rmse_mae (×10⁴, определения `tab3`).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import metr, paket_dannye as PD, paket_metr as PM, paket_prilozhenie as PR, puti, znach as Z
from .paket import _ravny

OUT = puti.REPO / "docs/plany/gibrid/paket/SRAVNENIE_G7d_S.csv"
DATA = puti.REPO / "data/regen/gl3v_gibrid"
KATALOGI = {"G7d": DATA / "krug_13", "S": DATA / "krug_15"}
SREZY = (("full", "full"), ("full_bez2022", "full"), ("T2019", "T2019"), ("full2026", "full2026"))  # (срез, источник)
IMENA = {"full": "2017–2025", "full_bez2022": "2017–2025 без 2022", "T2019": "тест 2019", "full2026": "2017–03.02.2026 (пул 2026)", "y2026": "05.01–03.02.2026 (пул 2026)"}
TOL = 1e-9


def sreza_cepochki(imya: str) -> dict:
    """Срезы цепочки как в пакете: `paket_dannye.vse_sreza` с рядом на урезанном пуле 2026 года из `UREZ_<имя>_h*.parquet` пакета."""
    urez = {h: pd.read_parquet(DATA / f"paket/{imya}/UREZ_{imya}_h{h}.parquet") for h in PD.GOR}
    return PD.vse_sreza(KATALOGI[imya], imya, KATALOGI[imya], PR.SPRAVKI[imya]["panel"], urez)


def soedinit(Dg: dict, Ds: dict) -> dict:
    """{(срез, h): кадр}: строки Г7д (`f_gib`) и столбец `f_s` цепочки С; ключи, tp и rv обязаны совпасть."""
    D = {}
    for k, Pg in Dg.items():
        Ps = Ds[k]
        if len(Pg) != len(Ps) or (Pg[["ticker", "date", "tp"]].to_numpy() != Ps[["ticker", "date", "tp"]].to_numpy()).any() or not np.allclose(Pg["rv"], Ps["rv"], rtol=1e-9, atol=0):
            raise ValueError(f"{k}: строки Г7д и С расходятся")
        D[k] = Pg.assign(f_s=Ps["f_gib"].to_numpy())
    return D


def _srez(D: dict, per: str, h: int) -> tuple:
    """(строки среза, окно годов): без 2022 — строки 2022 года по дате прогноза отброшены."""
    src = dict(SREZY)[per] if per in dict(SREZY) else "full2026"
    P = D[(src, h)]
    if per == "full_bez2022":
        P = P[P["date"].dt.year != 2022]
    return P, PD.okno_perioda(per) if per != "y2026" else (2026, 2026)


def _stroka(razdel: str, per: str, h: int, **kw) -> dict:
    return dict(razdel=razdel, period=IMENA[per], h=h) | kw


def m17_razdely(D: dict) -> list:
    """shest_chisel (full, т2019, 05.01–03.02.2026 и 2017–03.02.2026), bez_2022: М17 обеих цепочек, разность (минус — С лучше) и в процентах."""
    rows = []
    for per, rz in (("full", "shest_chisel"), ("T2019", "shest_chisel"), ("full_bez2022", "bez_2022"), ("full2026", "shest_chisel"), ("y2026", "shest_chisel")):
        for h in PD.GOR:
            P, god = _srez(D, per, h) if per != "y2026" else (D[("full2026", h)][D[("full2026", h)]["date"].dt.year == 2026], (2026, 2026))
            g, s = metr.m17(P, "f_gib", god), metr.m17(P, "f_s", god)
            rows.append(_stroka(rz, per, h, m17_g7d=g, m17_s=s, raznost=s - g, raznost_pct=100 * (s - g) / g, n_strok=int(metr.okno(P, god).sum())))
    return rows


def po_godam(D: dict) -> list:
    """По годам даты прогноза 2017–2025 (полный пул) и 05.01–03.02.2026 (пул 2026): М17 года обеих цепочек и разность; вклад года в М17 окна обеих цепочек и его разность (сумма по годам 2017–2025 = разность М17)."""
    rows = []
    for h in PD.GOR:
        for per, P, god in (("full", D[("full", h)], (2017, 2025)), ("y2026", D[("full2026", h)][D[("full2026", h)]["date"].dt.year == 2026], (2026, 2026))):
            a, b = (PM.po_godam(P, c, god).set_index("god") for c in ("f_gib", "f_s"))
            rows += [_stroka("po_godam", per, h, klyuch=str(y), m17_g7d=a.loc[y, "m17_goda"], m17_s=b.loc[y, "m17_goda"], raznost=b.loc[y, "m17_goda"] - a.loc[y, "m17_goda"],
                             vklad_g7d=a.loc[y, "vklad"], vklad_s=b.loc[y, "vklad"], vklad_raznost=b.loc[y, "vklad"] - a.loc[y, "vklad"], n_strok=int(a.loc[y, "n"])) for y in a.index]
    return rows


def po_bumagam(D: dict) -> list:
    """Средний QLIKE по бумагам обеих цепочек; для каждой бумаги — кто лучше; число бумаг, где С лучше / равны / хуже (full, без 2022, т2019, 2017–03.02.2026)."""
    rows = []
    for per in ("full", "full_bez2022", "T2019", "full2026"):
        for h in PD.GOR:
            P, god = _srez(D, per, h)
            g, s = PM.po_bumagam(P, "f_gib", god), PM.po_bumagam(P, "f_s", god)
            rows += [_stroka("po_bumagam", per, h, klyuch=t, m17_g7d=g[t], m17_s=s[t], raznost=s[t] - g[t], s_luchshe=bool(s[t] < g[t])) for t in g.index]
            rows.append(_stroka("po_bumagam_chislo", per, h, klyuch="число бумаг, где С лучше Г7д", m17_g7d=float(g.mean()), m17_s=float(s.mean()), raznost=float(s.mean() - g.mean()),
                                chislo_s_luchshe=int((s < g).sum()), chislo_ravno=int((s == g).sum()), chislo_s_huzhe=int((s > g).sum())))
    return rows


def poparno(D: dict) -> list:
    """Дибольд — Мариано, С против Г7д: d_t = потеря Г7д − потеря С (плюс — С лучше); обычный (нормальное, Ньюи — Уэст) и HLN; Холм по трём горизонтам среза."""
    rows = []
    for per in ("full", "full_bez2022", "T2019", "full2026"):
        r3 = []
        for h in PD.GOR:
            P, god = _srez(D, per, h)
            d = metr.d_t(P, "f_s", "f_gib", god).to_numpy()
            r3.append(_stroka("poparno_s_g7d", per, h, m17_g7d=metr.m17(P, "f_gib", god), m17_s=metr.m17(P, "f_s", god), **Z.dm(d, h)))
        for k in ("p2", "p2_hln"):
            for r, x in zip(r3, Z.holm([r[k] for r in r3])):
                r[f"{k}_holm3h"] = float(x)
        rows += r3
    for r in rows:
        r["raznost"] = r["m17_s"] - r["m17_g7d"]
    return rows


def rmse_mae(D: dict) -> list:
    """RMSE и MAE ×10⁴ (уровни RV, пул строк; `tab3.metr`) обеих цепочек: full, без 2022, т2019, 2017–03.02.2026."""
    rows = []
    for per in ("full", "full_bez2022", "T2019", "full2026"):
        for h in PD.GOR:
            P, god = _srez(D, per, h)
            a, b = PM.metriki(P, "f_gib", god), PM.metriki(P, "f_s", god)
            rows.append(_stroka("rmse_mae", per, h, rmse_g7d=a["rmse"], rmse_s=b["rmse"], mae_g7d=a["mae"], mae_s=b["mae"], m17_g7d=a["qlike"], m17_s=b["qlike"], raznost=b["qlike"] - a["qlike"], n_strok=a["n"]))
    return rows


def tablica(D: dict) -> pd.DataFrame:
    t = pd.DataFrame([*m17_razdely(D), *po_godam(D), *po_bumagam(D), *poparno(D), *rmse_mae(D)])
    t["znak"] = "разность = М17(С) − М17(Г7д), минус — С лучше; mean_d = потеря Г7д − потеря С, плюс — С лучше"
    return t


def sverki(t: pd.DataFrame) -> list:
    """М17 обеих цепочек против таблиц пакетов (PO_GODAM «итого»), числа задания и таблицы кругов 13 и 15 (`REZ.csv`)."""
    out, rz = [], {"G7d": pd.read_csv(PR.REG / "krug_13/REZ.csv"), "S": pd.read_csv(PR.REG / "krug_15/REZ.csv")}
    for ch, kol in (("G7d", "m17_g7d"), ("S", "m17_s")):
        g = pd.read_csv(PR.REG / f"paket/{ch}/PO_GODAM.csv")
        for per, rper, pk in (("full", "full", "full"), ("T2019", "T2019", "T2019"), ("full_bez2022", "full_bez2022", None), ("full2026", None, "full2026")):
            for h in PD.GOR:
                a = float(t[(t["razdel"].isin(["shest_chisel", "bez_2022"])) & (t["period"] == IMENA[per]) & (t["h"] == h)][kol].iloc[0])
                if pk:
                    b = g[(g["period"] == pk) & (g["h"] == h) & (g["god"] == "итого")]["m17_gibrid"].iloc[0]
                    out.append((f"{ch} {per} h{h}: сравнение против PO_GODAM пакета", abs(a - float(b)), TOL))
                if rper:
                    r = rz[ch]
                    e = r[(r["pravilo"] == ch) & (r["h"] == h) & (r["period"] == rper)]["m17"].iloc[0]
                    out.append((f"{ch} {per} h{h}: сравнение против REZ круга", abs(a - float(e)), TOL))
    for h in PD.GOR:  # сумма разностей вкладов лет 2017–2025 = разность М17 full (Σ по годам = М17 окна)
        y = t[(t["razdel"] == "po_godam") & (t["period"] == IMENA["full"]) & (t["h"] == h)]
        r = t[(t["razdel"] == "shest_chisel") & (t["period"] == IMENA["full"]) & (t["h"] == h)]["raznost"].iloc[0]
        out.append((f"по годам: Σ разностей вкладов = разность М17 full h{h}", abs(float(y["vklad_raznost"].sum()) - float(r)), TOL))
    return out


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    t = tablica(soedinit(sreza_cepochki("G7d"), sreza_cepochki("S")))
    if check:
        same = OUT.exists() and _ravny(t, pd.read_csv(OUT))
        print(f"SRAVNENIE_G7d_S.csv: {len(t)} строк — {'совпала' if same else 'РАСХОДИТСЯ'}")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT, index=False)
        same = True
    sv = sverki(t)
    bad = [x for x in sv if not x[1] <= x[2]]
    print(f"сверок: {len(sv)}, расхождений: {len(bad)}; макс. отклонение {max((x[1] for x in sv), default=0.0):.2e}")
    for x in bad:
        print("РАСХОДИТСЯ:", x)
    ok = same and not bad
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
