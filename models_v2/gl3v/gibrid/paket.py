"""Пакет Z11: описание принятой цепочки гибрида в двух периодах (2017–2025 и по 03.02.2026) — по годам, по бумагам, вклад компонент и слоёв, веса во времени, попарные тесты, таблицы 3.5–3.8,
ряды для стратегий (σ = √f с проверкой сдвига), материалы приложения. Ничего не отбирает и не меняет прогнозы.

`python3 -m models_v2.gl3v.gibrid.paket --ryady data/regen/gl3v_gibrid/krug_6 --imya G6p [--ryady2026 <каталог>] [--opredelenie <файл>] [--check]`
Вход — каталог рядов цепочки `<имя>_{full,T2019}_h{1,5,22}.parquet` (ticker, date, tp, f, rv, loss); `--ryady2026` — каталог с `<имя>_Y2026_h*.parquet` (строки 05.01–03.02.2026): без него столбцы
второго периода пусты («ждёт круга 7»). Пишет `docs/plany/gibrid/paket/<имя>/*.csv|md` и `data/regen/gl3v_gibrid/paket/<имя>/` (ряды σ, `SDVIG_<имя>.csv`, `SHA256SUMS.txt`).
Вклад компонент и слоёв и веса во времени — пересчёт цепочки: код цепочки задан для Г6п (`paket_vklad`); для другой цепочки эти две таблицы не строятся (в них одна строка-пометка).
`--check` пересчитывает всё и сверяет с записанным (ничего не пишет), сверяет М17 гибрида с таблицей круга, М17 компонент — с записками, пересчёт цепочки — с рядами; rc 0 — всё совпало.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, paket_dannye as PD, paket_prilozhenie as PR, paket_sigma as SG, paket_tabl as PT, paket_vklad as PVK, puti
from .krug1 import GOR

TOL = 1e-9
CHISLA_4 = {"G6p": {("full", 1): 0.2927, ("full", 5): 0.5643, ("full", 22): 0.7381, ("T2019", 1): 0.2256, ("T2019", 5): 0.3413, ("T2019", 22): 0.3954}}
JDET = PT.JDET


def papki(imya: str) -> tuple:
    return puti.REPO / "docs/plany/gibrid/paket" / imya, puti.REPO / "data/regen/gl3v_gibrid/paket" / imya


def schitat_cepochku() -> tuple:
    """(baza {(per, h): результат}, komp [результаты]) — пересчёт Г6п и вычеркивания; три процесса."""
    z = PVK.zadachi()
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_zadacha, z, chunksize=1))
    baza = {(r["per"], r["h"]): r for z_, r in zip(z, res) if z_[0] == "baza"}
    return baza, [r for z_, r in zip(z, res) if z_[0] == "komp"]


def _zadacha(z: tuple) -> dict:
    return PVK.zadacha_baza(z) if z[0] == "baza" else PVK.zadacha_komp(z)


def tablicy_vesa(baza: dict) -> pd.DataFrame:
    parts = []
    for (per, h), b in sorted(baza.items()):
        for razdel, k in (("ves_pravila", "vesa"), ("mnozhitel_vyhodnoj", "mnozh"), ("effekt_ves_god", "eff")):
            parts.append(b[k].assign(razdel=razdel, period=per, h=h))
    return pd.concat(parts, ignore_index=True)[["razdel", "period", "h", "klyuch", "imya", "komponenta", "znachenie", "n"]]


def pustye_vklad(imya: str) -> tuple:
    p = pd.DataFrame([dict(period="", h=0, pometka=f"код цепочки {imya} для пересчёта вклада не задан (`paket_vklad` — только G6p)")])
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
        P = pd.read_parquet(PD.Path(panel_dir) / f"PANEL_R_full_h{h}.parquet")
        P = P[P["v_m17"]]
        for c in PR.PP.sostav(h):
            out[(c, h)] = K1.m17_per(P, K1.ZERNA if (c == "f_lgbm" and h == 5) else c, "full")
    return out


def sverki(imya: str, T: dict, baza: dict | None, kat) -> list:
    """Расхождения: [(описание, значение, допуск)] — М17 гибрида против таблицы круга и против четырёх знаков; М17 компонент против записок; пересчёт цепочки против рядов; p против ZNACH круга."""
    out, sp = [], PR.SPRAVKI.get(imya)
    g, b = T["PO_GODAM"], T["PO_BUMAGAM"]
    for per, h in [(p, h) for p in ("full", "T2019") for h in GOR]:
        a = float(g[(g["period"] == per) & (g["h"] == h) & (g["god"] == "итого")]["m17_gibrid"].iloc[0])
        c = float(b[(b["period"] == per) & (b["h"] == h) & (b["vid"] == "m17")]["qlike_gibrid"].iloc[0])
        out.append((f"PO_GODAM = PO_BUMAGAM {per} h{h}", abs(a - c), TOL))
        if sp:
            r = pd.read_csv(sp["rez"])
            e = float(r[(r["pravilo"] == sp["pravilo"]) & (r["h"] == h) & (r["period"] == per)]["m17"].iloc[0])
            out.append((f"М17 гибрида против {sp['rez'].parent.name}/REZ.csv {per} h{h}", abs(a - e), TOL))
        if imya in CHISLA_4:
            out.append((f"М17 гибрида {per} h{h} против записанного {CHISLA_4[imya][(per, h)]}", abs(round(a, 4) - CHISLA_4[imya][(per, h)]), 1e-12))
    s = pd.read_csv(PR.REG / "sverka/SVERKA_M17_OBSHCHIE.csv")
    for r in s[s["period"].isin(["full", "T2019"])].itertuples():
        for k in ("harj", "lgbm", "xgb"):
            a = float(g[(g["period"] == r.period) & (g["h"] == r.h) & (g["god"] == "итого")][f"m17_{k}"].iloc[0])
            out.append((f"М17 {k} {r.period} h{r.h} против записки", abs(a - getattr(r, k)), 5e-7))
    for (per, h), bz in (baza or {}).items():
        R = pd.read_parquet(PD.fajl_ryada(kat, imya, per, h))
        m = bz["keys"].assign(f=bz["f"]).merge(R, on=["ticker", "date"], suffixes=("", "_r"))
        out.append((f"пересчёт цепочки против ряда {per} h{h} (отн. |Δf|, строк {len(m)} из {len(R)})", float(np.abs(m["f"] / m["f_r"] - 1).max()) if len(m) >= len(R) else float("inf"), TOL))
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
    """p гибрида против HAR-J в POPARNO против `ZNACH.csv` круга (pravilo = G6p): p2, p1, p2_hln, относительно 1e-6."""
    if not sp:
        return []
    z = pd.read_csv(sp["rez"].parent / "ZNACH.csv")
    out = []
    for r in P[P["protiv"] == "HAR-J"].itertuples():
        e = z[(z["pravilo"] == "G6p") & (z["period"] == r.period) & (z["h"] == r.h)]
        for k in ("p2", "p1", "p2_hln"):
            out.append((f"{k} против ZNACH круга {r.period} h{r.h}", abs(getattr(r, k) / float(e[k].iloc[0]) - 1), 1e-6))
    return out


def sobrat(a) -> tuple:
    """Всё содержимое пакета: ({имя csv: кадр}, {имя parquet: кадр}, {имя md: текст}, baza, sverki)."""
    imya = a.imya
    D = PD.vse_sreza(a.ryady, imya, a.ryady2026, a.panel)
    T = {"PO_GODAM": PT.po_godam(D), "PO_BUMAGAM": PT.po_bumagam(D), "POPARNO": PT.poparno(D)}
    T |= {"TABL_3_5": PT.tabl_3_5(D), "TABL_3_6": PT.tabl_3_6(D), "TABL_3_7": PT.tabl_3_7(T["POPARNO"]), "TABL_3_8": PT.tabl_3_8(D)}
    baza = None
    if imya in PR.SPRAVKI:
        baza, komp = schitat_cepochku()
        T |= {"VKLAD_KOMPONENT": PVK.vklad_tablica(baza, komp), "VESA_VO_VREMENI": tablicy_vesa(baza)}
    else:
        T |= dict(zip(("VKLAD_KOMPONENT", "VESA_VO_VREMENI"), pustye_vklad(imya)))
    S, sd = ryady_sigma(D, imya)
    csv_d = {f"{k}.csv": v for k, v in T.items()}
    par = {f"SIGMA_{imya}_h{h}.parquet": S[h] for h in GOR}
    txt = {"PRILOZHENIE.md": PR.tekst(imya, a.ryady, a.ryady2026, m17_pula(a.panel), a.opredelenie)}
    return csv_d, par, txt, sd, baza, sverki(imya, T, baza, a.ryady)


def _ravny(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        if a[c].dtype.kind == "f" or b[c].dtype.kind == "f":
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
    p.add_argument("--panel", default=str(PD.PANEL_R))
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv[1:])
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
