"""Пакет Z11: описание принятой цепочки гибрида в двух периодах (2017–2025 и по 03.02.2026) — по годам, по бумагам, вклад компонент и слоёв, веса во времени, попарные тесты, таблицы 3.5–3.8,
ряды для стратегий (σ = √f с проверкой сдвига), материалы приложения. Ничего не отбирает и не меняет прогнозы.

`python3 -m models_v2.gl3v.gibrid.paket --ryady data/regen/gl3v_gibrid/krug_6 --imya G6p [--ryady2026 <каталог>] [--opredelenie <файл>] [--check]`
Вход — каталог рядов цепочки `<имя>_{full,T2019}_h{1,5,22}.parquet` (ticker, date, tp, f, rv, loss); `--ryady2026` — каталог с `<имя>_Y2026_h*.parquet` (строки 05.01–03.02.2026): без него столбцы
второго периода пусты («ждёт круга 7»). Пишет `docs/plany/gibrid/paket/<имя>/*.csv|md` и `data/regen/gl3v_gibrid/paket/<имя>/` (ряды σ, `SDVIG_<имя>.csv`, `SHA256SUMS.txt`).
Вклад компонент и слоёв и веса во времени — пересчёт цепочки: код цепочки задан для Г6п, Г7п, Г7д, С и цепочек круга 18 Г18д, Г18р, С18р и круга 19 Г19д, Г19р, С19р (ступень «второй проход»; `paket_vklad.CEPOCHKI`; Г7п — `paket_g7p`, С — `paket_s`, круг 18 — `paket_k18`, круг 19 — `paket_k19`);
для другой цепочки эти две таблицы не строятся (в них одна строка-пометка).
Г7п: цепочка пересчитывается и на ленте full + 2026 с пулом 2026 года — число «2017 – 03.02.2026» берётся с неё (`UREZ_<имя>_h*.parquet`); склейка полного пула 2017–2025 со строками 2026 — отдельный срез с подписью.
`--check` пересчитывает всё и сверяет с записанным (ничего не пишет), сверяет М17 гибрида с таблицей круга, М17 компонент — с записками, пересчёт цепочки — с рядами; rc 0 — всё совпало.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, paket_dannye as PD, paket_prilozhenie as PR, paket_sigma as SG, paket_tabl as PT, paket_vklad as PVK, puti
from . import paket_k21 as PK21, paket_k28 as PK28
from .krug1 import GOR

PVK.CEPOCHKI[PK28.NAME] = PK28.zapis()
PR.SPRAVKI[PK28.NAME] = PK28.SPEC

TOL = 1e-9
CHISLA_4 = {"G6p": (4, {("full", 1): 0.2927, ("full", 5): 0.5643, ("full", 22): 0.7381, ("T2019", 1): 0.2256, ("T2019", 5): 0.3413, ("T2019", 22): 0.3954}),
            "G7p": (5, {("full", 1): 0.29184, ("full", 5): 0.56321, ("full", 22): 0.73666, ("T2019", 1): 0.22534, ("T2019", 5): 0.34099, ("T2019", 22): 0.39538}),
            "G7d": (6, {("full", 1): 0.291806, ("full", 5): 0.563207, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.340976, ("T2019", 22): 0.395381}),
            "S": (6, {("full", 1): 0.287874, ("full", 5): 0.542825, ("full", 22): 0.683335, ("T2019", 1): 0.223816, ("T2019", 5): 0.335545, ("T2019", 22): 0.392105}),
            "G18d": (6, {("full", 1): 0.291950, ("full", 5): 0.562470, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395381}),
            "G18r": (6, {("full", 1): 0.291805, ("full", 5): 0.561180, ("full", 22): 0.731311, ("T2019", 1): 0.225328, ("T2019", 5): 0.330005, ("T2019", 22): 0.390252}),
            "S18r": (6, {("full", 1): 0.287874, ("full", 5): 0.540465, ("full", 22): 0.680133, ("T2019", 1): 0.223816, ("T2019", 5): 0.324390, ("T2019", 22): 0.387667}),
            "G19d": (6, {("full", 1): 0.291950, ("full", 5): 0.562499, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395381}),
            "G19r": (6, {("full", 1): 0.291805, ("full", 5): 0.561164, ("full", 22): 0.731173, ("T2019", 1): 0.225328, ("T2019", 5): 0.330005, ("T2019", 22): 0.390252}),
            "S19r": (6, {("full", 1): 0.287874, ("full", 5): 0.540448, ("full", 22): 0.680233, ("T2019", 1): 0.223816, ("T2019", 5): 0.324390, ("T2019", 22): 0.387667}),
            "G21": (6, {("full", 1): 0.291950, ("full", 5): 0.561565, ("full", 22): 0.661191, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395239}),
            "G21r": (6, {("full", 1): 0.291805, ("full", 5): 0.560229, ("full", 22): 0.655700, ("T2019", 1): 0.225328, ("T2019", 5): 0.330005, ("T2019", 22): 0.390111}),
            "S21r": (6, {("full", 1): 0.287874, ("full", 5): 0.540301, ("full", 22): 0.625513, ("T2019", 1): 0.223816, ("T2019", 5): 0.324369, ("T2019", 22): 0.387703})}  # (знаков, числа задания)
RAZDELY_PARAMETROV = (("ДК", "koefficient_c_dk"), ("Лп", "mnozhitel_lp"), ("Рс", "koefficient_rs"), ("Др", "parametry_dr"))  # префикс имени → раздел VESA_VO_VREMENI (параметры слоёв по месяцам)
JDET = PT.JDET


def papki(imya: str) -> tuple:
    return puti.REPO / "docs/plany/gibrid/paket" / imya, puti.REPO / "data/regen/gl3v_gibrid/paket" / imya


def schitat_cepochku(imya: str = "G6p") -> tuple:
    """(baza {(per, h): результат}, komp [результаты]) — пересчёт цепочки и вычеркивания; три процесса."""
    z = PVK.zadachi(imya)
    cached = {}
    if imya == PK28.NAME:
        cached_jobs = [job for job in z if job[0] == "komp" and job[3] != 22]
        cached_results = PK28.gotovye_komponenty(cached_jobs)
        cached = dict(zip(cached_jobs, cached_results))
    todo = [job for job in z if job not in cached]
    with ProcessPoolExecutor(max_workers=3) as ex:
        computed = ex.map(_zadacha, todo, chunksize=1)
        res = dict(zip(todo, computed)) | cached
    baza = {(res[job]["per"], res[job]["h"]): res[job] for job in z if job[0] == "baza"}
    return baza, [res[job] for job in z if job[0] == "komp"]


def _zadacha(z: tuple) -> dict:
    run = PVK.zadacha_baza if z[0] == "baza" else PVK.zadacha_komp
    if z[1] == PK28.NAME and z[3] == 22:
        _, cols = PK28.dannye28(z[2])
        with PK28.basis(PK28.anchors(cols)):
            return run(z)
    return run(z)


def tablicy_vesa(baza: dict) -> pd.DataFrame:
    parts = []
    for (per, h), b in sorted(baza.items()):
        mn = b["mnozh"]
        pr = {rz: mn["imya"].str.startswith(p) for p, rz in RAZDELY_PARAMETROV}  # коэффициент c слагаемого g² (ДК), множитель Лп и γ слоя Рс — отдельные разделы
        ostalnye = ~pd.concat(list(pr.values()), axis=1).any(axis=1)
        for razdel, x in (("ves_pravila", b["vesa"]), ("mnozhitel_vyhodnoj", mn[ostalnye]), *((rz, mn[m]) for rz, m in pr.items()), ("effekt_ves_god", b["eff"])):
            if len(x):
                parts.append(x.assign(razdel=razdel, period=per, h=h))
    return pd.concat(parts, ignore_index=True)[["razdel", "period", "h", "klyuch", "imya", "komponenta", "znachenie", "n"]]


def pustye_vklad(imya: str) -> tuple:
    p = pd.DataFrame([dict(period="", h=0, pometka=f"код цепочки {imya} для пересчёта вклада не задан (`paket_vklad.CEPOCHKI`)")])
    return p, p


def ryady_sigma(D: dict, imya: str) -> tuple:
    """({h: σ-ряд}, SDVIG): full + 2026 (строки Y2026 с рядом цепочки); проверка сдвига на всём ряду."""
    S, R1 = {}, None
    for h in GOR:
        parts = [D[(p, h)] for p in ("full", "Y2026") if D[(p, h)]["f_gib"].notna().all() and len(D[(p, h)])]
        R = pd.concat(parts, ignore_index=True)[["ticker", "date", "tp", "f_gib", "rv"]].rename(columns={"f_gib": "f"})
        S[h] = SG.sigma_ryad(R)
        R1 = R if h == 1 else R1
    return S, pd.DataFrame([SG.proverka_sdvig(S[h], R1, h, imya) for h in GOR])


def m17_pula(panel_dir) -> dict:
    """М17 full каждого ряда пула из панели (для таблицы пула приложения): {(столбец, h): М17}."""
    out = {}
    for h in GOR:
        P = pd.read_parquet(PD.fajl_paneli(panel_dir, "full", h))
        P = P[P["v_m17"]]
        for c in PR.PP.sostav(h):
            out[(c, h)] = K1.m17_per(P, K1.ZERNA if (c == "f_lgbm" and h == 5) else c, "full")
    return out


def stupen(d: pd.DataFrame, sp: dict) -> pd.DataFrame:
    """Таблицы круга со ступенями (`stupen`, круг 19): строки ступени цепочки (`SPRAVKI[...]['stupen']`); без ключа — таблица целиком."""
    return d[d["stupen"] == sp["stupen"]] if "stupen" in sp else d


def sverka_period(P: pd.DataFrame, ref: pd.DataFrame, gib: str = "G7p") -> list:
    """Таблица PERIOD_2026 пакета против `PERIOD_2026.csv` круга (ключ h, pul, srez, ryad; гибрид = ряд `gib` круга; прочие ряды круга в пакете не считаются): М17 и число строк, до 1e-9; строки круга,
    которых в пакете нет, — расхождение."""
    out, p = [], P.set_index(["h", "pul", "srez", "ryad"])
    for r in ref[ref["ryad"].isin([gib, "harj", "lgbm", "xgb"])].itertuples():
        k = (r.h, r.pul, r.srez, "gibrid" if r.ryad == gib else r.ryad)
        x = p.loc[k] if k in p.index else None
        out += [(f"PERIOD_2026 {k}: М17 против круга 7", float("inf") if x is None else abs(float(x["m17"]) - r.m17), TOL),
                (f"PERIOD_2026 {k}: строк против круга 7", float("inf") if x is None else abs(float(x["n_strok"]) - r.n_strok), 0.5)]
    return out


def sverka_razlozhenie(V: pd.DataFrame, R: pd.DataFrame, ryad: str) -> list:
    """Две части слоя Дс в `VKLAD_KOMPONENT` («помеченные строки», «пересчёт оценок»; приращение = М17 без слоя − М17 цепочки) против `RAZLOZHENIE_A.csv` круга 18 (ряд `ryad`; там часть = М17 цепочки − М17 Г7д): равны с обратным знаком до 1e-9."""
    out = []
    for r in R[R["ryad"] == ryad].itertuples():
        for nm, ref in (("Дс: помеченные строки", r.pomechennye), ("Дс: пересчёт оценок", r.pereschet_otsenok)):
            x = V[(V["vid"] == "sloj") & (V["imya"] == nm) & (V["h"] == r.h) & (V["period"] == r.period)]
            out.append((f"{nm} {r.period} h{r.h} против RAZLOZHENIE_A", float("inf") if x.empty else abs(float(x["prirashchenie"].iloc[0]) + float(ref)), TOL))
    return out


def sverka_shirota(V: pd.DataFrame, S: pd.DataFrame) -> list:
    """Таблица слоя Ог-ш по годам (`VKLAD_OG_SH`, период full) против `SHIROTA.csv` круга 21 (слой «Ог-ш»): число дат, дат с широтой ≥ 0,5, строк, строк срабатывания слоя и исходного Ог; для 2019 и 2022 годов — перечни дат (текст)."""
    out, s = [], S[S["sloj"] == "Ог-ш"].set_index(["h", "god"])
    for r in V[V["period"] == "full"].itertuples():
        e = s.loc[(r.h, r.god)]
        out += [(f"VKLAD_OG_SH full h{r.h} год {r.god}: {k} против SHIROTA круга", abs(getattr(r, k) - float(e[k])), 0.5) for k in ("n_dat", "n_dat_shirota", "n_strok", "n_srab", "n_srab_ishodnyj")]
        out += [(f"VKLAD_OG_SH full h{r.h} год {r.god}: {k} против SHIROTA круга", 0.0 if str(getattr(r, k) or "") == str(e[k]) else float("inf"), 0.5) for k in ("daty_shirota", "daty_srab") if r.god in (2019, 2022)]
    return out


def sverka_urez(urez: dict, kat2026, imya: str) -> list:
    """Ряд на урезанном пуле для строк 2026 года против ряда `<имя>_Y2026_h*` круга (отн. |Δf|, те же строки)."""
    out = []
    for h, u in urez.items():
        if kat2026 is None:
            continue
        R = pd.read_parquet(PD.fajl_ryada(kat2026, imya, "Y2026", h))
        m = R.merge(u, on=["ticker", "date"], suffixes=("", "_u"))
        out.append((f"ряд на урезанном пуле против {imya}_Y2026 h{h} (строк {len(m)} из {len(R)})", float(np.abs(m["f"] / m["f_u"] - 1).max()) if len(m) == len(R) else float("inf"), TOL))
    return out


def sverki(imya: str, T: dict, baza: dict | None, kat, kat2026=None, urez: dict | None = None) -> list:
    """Расхождения: [(описание, значение, допуск)] — М17 гибрида против таблицы круга и против записанных знаков; М17 компонент против записок; пересчёт цепочки против рядов; p против ZNACH круга;
    второй период против `PERIOD_2026.csv` круга."""
    out, sp = [], PR.SPRAVKI.get(imya)
    g, b = T["PO_GODAM"], T["PO_BUMAGAM"]
    for per, h in [(p, h) for p in ("full", "T2019") for h in GOR]:
        a = float(g[(g["period"] == per) & (g["h"] == h) & (g["god"] == "итого")]["m17_gibrid"].iloc[0])
        c = float(b[(b["period"] == per) & (b["h"] == h) & (b["vid"] == "m17")]["qlike_gibrid"].iloc[0])
        out.append((f"PO_GODAM = PO_BUMAGAM {per} h{h}", abs(a - c), TOL))
        if sp:
            r = stupen(pd.read_csv(sp["rez"]), sp)
            e = float(r[(r["pravilo"] == sp["pravilo"]) & (r["h"] == h) & (r["period"] == per)]["m17"].iloc[0])
            out.append((f"М17 гибрида против {sp['rez'].parent.name}/REZ.csv {per} h{h}", abs(a - e), TOL))
        if imya in CHISLA_4:
            zn, chisla = CHISLA_4[imya]
            out.append((f"М17 гибрида {per} h{h} против записанного {chisla[(per, h)]}", abs(round(a, zn) - chisla[(per, h)]), 1e-12))
    s = pd.read_csv(PR.REG / "sverka/SVERKA_M17_OBSHCHIE.csv")
    for r in s[s["period"].isin(["full", "T2019"])].itertuples():
        for k in ("harj", "lgbm", "xgb"):
            a = float(g[(g["period"] == r.period) & (g["h"] == r.h) & (g["god"] == "итого")][f"m17_{k}"].iloc[0])
            out.append((f"М17 {k} {r.period} h{r.h} против записки", abs(a - getattr(r, k)), 5e-7))
    for (per, h), bz in (baza or {}).items():
        if per == "Y2026" and kat2026 is None:
            continue
        R = pd.read_parquet(PD.fajl_ryada(kat2026 if per == "Y2026" else kat, imya, per, h))
        m = bz["keys"].assign(f=bz["f"]).merge(R, on=["ticker", "date"], suffixes=("", "_r"))
        out.append((f"пересчёт цепочки против ряда {per} h{h} (отн. |Δf|, строк {len(m)} из {len(R)})", float(np.abs(m["f"] / m["f_r"] - 1).max()) if len(m) >= len(R) else float("inf"), TOL))
    if sp and sp.get("period2026") and urez:
        out += sverka_period(T["PERIOD_2026"], stupen(pd.read_csv(sp["period2026"]), sp), sp.get("ryad_kruga", "G7p")) + sverka_urez(urez, kat2026, imya)
    if sp and sp.get("razlozhenie") and baza:
        out += sverka_razlozhenie(T["VKLAD_KOMPONENT"], pd.read_csv(sp["razlozhenie"]), sp["ryad_kruga"])
    if sp and sp.get("shirota") and "VKLAD_OG_SH" in T:
        out += sverka_shirota(T["VKLAD_OG_SH"].fillna(""), pd.read_csv(sp["shirota"], keep_default_na=False))
    return out + sverka_znach(sp, T["POPARNO"]) + nezavisimo(imya, kat, T["PO_GODAM"])


def nezavisimo(imya: str, kat, g: pd.DataFrame) -> list:
    """Независимый счёт гибрида прямо из файлов рядов, без `gibrid.metr`: QLIKE = r − ln r − 1, r = rv / f; М17 = среднее по бумагам среднего потери бумаги; М17 каждого года даты прогноза."""
    out = []
    for per in ("full", "T2019"):
        for h in GOR:
            R = pd.read_parquet(PD.fajl_ryada(kat, imya, per, h))
            r = R["rv"].to_numpy(float) / R["f"].to_numpy(float)
            R = R.assign(q=r - np.log(r) - 1, y=R["date"].dt.year)
            t = g[(g["period"] == per) & (g["h"] == h)].set_index("god")["m17_gibrid"]
            out.append((f"независимый М17 {per} h{h}", abs(R.groupby("ticker")["q"].mean().mean() - t["итого"]), 1e-12))
            for y, x in R.groupby("y"):
                out.append((f"независимый М17 {per} h{h} {y}", abs(x.groupby("ticker")["q"].mean().mean() - t[str(y)]), 1e-12))
    return out


def sverka_znach(sp, P: pd.DataFrame) -> list:
    """p гибрида против HAR-J в POPARNO против `ZNACH.csv` круга (pravilo = `sp['znach']`): p2, p1, p2_hln, относительно 1e-6; период второго периода в ZNACH круга нет."""
    if not sp:
        return []
    z = stupen(pd.read_csv(sp.get("znach_fajl", sp["rez"].parent / "ZNACH.csv")), sp)
    out = []
    for r in P[(P["protiv"] == "HAR-J") & P["p2"].notna() & P["period"].isin(["full", "full_bez2022", "T2019"])].itertuples():
        e = z[(z["pravilo"] == sp["znach"]) & (z["period"] == r.period) & (z["h"] == r.h)]
        for k in ("p2", "p1", "p2_hln"):
            out.append((f"{k} против ZNACH круга {r.period} h{r.h}", abs(getattr(r, k) / float(e[k].iloc[0]) - 1), 1e-6))
    return out


def sobrat(a) -> tuple:
    """Всё содержимое пакета: ({имя csv: кадр}, {имя parquet: кадр}, {имя md: текст}, baza, sverki)."""
    imya = a.imya
    baza, komp = schitat_cepochku(imya) if imya in PVK.CEPOCHKI else (None, None)  # цепочка пересчитывается из панелей (в том числе лента урезанного пула 2026 года)
    urez = PVK.urez_ryady(baza) if baza and any(p == "Y2026" for p, _ in baza) else None
    D = PD.vse_sreza(a.ryady, imya, a.ryady2026, a.panel, urez)
    T = {"PO_GODAM": PT.po_godam(D), "PO_BUMAGAM": PT.po_bumagam(D), "M17_PO_RYADAM": PT.m17_po_ryadam(D), "POPARNO": PT.poparno(D)}
    T |= {"TABL_3_5": PT.tabl_3_5(D), "TABL_3_6": PT.tabl_3_6(D),
          "TABL_3_7": PT.tabl_3_7(T["POPARNO"], s_gorizontom=imya in (*PK21.CEPOCHKI, PK28.NAME)),
          "TABL_3_8": PT.tabl_3_8(D)}
    if urez:
        T["PERIOD_2026"] = PT.period_2026(D)
    if baza:
        T |= {"VKLAD_KOMPONENT": PVK.vklad_tablica(baza, komp), "VESA_VO_VREMENI": tablicy_vesa(baza)}
        if any(b.get("dop") is not None for b in baza.values()):  # слой по годам (Z50, Ог-ш)
            T["VKLAD_OG_SH"] = pd.concat([b["dop"] for _, b in sorted(baza.items())], ignore_index=True)
    else:
        T |= dict(zip(("VKLAD_KOMPONENT", "VESA_VO_VREMENI"), pustye_vklad(imya)))
    S, sd = ryady_sigma(D, imya)
    csv_d = {f"{k}.csv": v for k, v in T.items()}
    par = {f"SIGMA_{imya}_h{h}.parquet": S[h] for h in GOR} | {f"UREZ_{imya}_h{h}.parquet": u for h, u in (urez or {}).items()}
    txt = {"PRILOZHENIE.md": PR.tekst(imya, a.ryady, a.ryady2026, m17_pula(a.panel), a.opredelenie, a.panel)}
    return csv_d, par, txt, sd, baza, sverki(imya, T, baza, a.ryady, a.ryady2026, urez)


def _ravny(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        if a[c].dtype.kind in "fiu" and b[c].dtype.kind in "fiu" and "f" in (a[c].dtype.kind + b[c].dtype.kind):  # столбец, пустой в одной из сторон («» ↔ NaN), сравнивается как текст
            if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=TOL, atol=TOL, equal_nan=True):
                return False
        elif not (a[c].fillna("").astype(str).to_numpy() == b[c].fillna("").astype(str).to_numpy()).all():
            return False
    return True


def sums(d, names) -> str:
    return "".join(f"{PD.sha256(d / n)}  {n}\n" for n in names)


def zapis_ili_sverka(a, csv_d: dict, par: dict, txt: dict, sd: pd.DataFrame) -> bool:
    dt, dd = papki(a.imya)
    sd_name = f"SDVIG_{a.imya}.csv"
    ok = True
    for nm, kat, kind, v in [(n, dt, "csv", v) for n, v in csv_d.items()] + [(n, dd, "parquet", v) for n, v in par.items()] + [(sd_name, dd, "csv", sd)] + [(n, dt, "md", v) for n, v in txt.items()]:
        f = kat / nm
        if a.check:
            old = f.read_text(encoding="utf-8") if kind == "md" and f.exists() else (pd.read_parquet(f) if kind == "parquet" and f.exists() else (pd.read_csv(f) if f.exists() else None))
            same = old is not None and ((old == v) if kind == "md" else _ravny(v.reset_index(drop=True), old))
            ok &= bool(same)
            print(f"{nm}: {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            kat.mkdir(parents=True, exist_ok=True)
            {"csv": lambda: v.to_csv(f, index=False), "parquet": lambda: v.to_parquet(f, index=False), "md": lambda: f.write_text(v, encoding="utf-8")}[kind]()
    names = [*par, sd_name]
    if a.check:
        f = dd / "SHA256SUMS.txt"
        same = f.exists() and f.read_text(encoding="utf-8") == sums(dd, names)
        ok &= same
        print(f"SHA256SUMS.txt: {'совпал' if same else 'РАСХОДИТСЯ'}")
    else:
        (dd / "SHA256SUMS.txt").write_text(sums(dd, names), encoding="utf-8")
    return ok


def main(argv: list) -> int:
    p = argparse.ArgumentParser(prog="paket", description=__doc__.split("\n")[0])
    p.add_argument("--ryady", required=True)
    p.add_argument("--imya", required=True)
    p.add_argument("--ryady2026", default=None)
    p.add_argument("--opredelenie", default=None)
    p.add_argument("--panel", default=None, help="каталог панелей (по умолчанию — панель круга цепочки: panel_r_ для Г6п, panel_r7 для Г7п)")
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv[1:])
    a.panel = a.panel or str(PR.SPRAVKI.get(a.imya, {}).get("panel", PD.PANEL_R))
    csv_d, par, txt, sd, baza, sv = sobrat(a)
    ok = zapis_ili_sverka(a, csv_d, par, txt, sd)
    bad = [x for x in sv if not x[1] <= x[2]]
    print(f"сверок: {len(sv)}, расхождений: {len(bad)}; макс. отклонение {max((x[1] for x in sv), default=0.0):.2e}")
    for x in bad:
        print("РАСХОДИТСЯ:", x)
    print("проверка сдвига:", {r.ryad: bool(r.ok) for r in sd.itertuples()})
    ok &= not bad and bool(sd["ok"].all())
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
