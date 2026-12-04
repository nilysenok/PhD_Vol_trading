"""M1, часть 3: разбор провала честного варианта и границы (Д-008, п. 1). Пишет docs/plany/diap/tables/m_*.csv и строки круга 0
реестра попыток. Запуск: python3 scripts/diap/m_diagnostika.py [--vyhod папка кэша] [--processy 4] [--stavka файл]
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_granicy as G  # noqa: E402
import m_otbor as M  # noqa: E402
import m_ustojchivost as U  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

TABL = M.ROOT / "docs/plany/diap/tables"
L7 = M.ROOT / "docs/plany/diap/vyhod/l7"
KRUG = 0


def zapis(df, imya):
    TABL.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(TABL / imya, index=False)
    return df


def nizhnyaya(kesh, rf, vyhod):
    """Пункт 2: шесть показателей каждой конфигурации (одна на 17 бумагах) за 2022–2025; квантили; по каждой бумаге."""
    svod, po_tk, mas = [], [], {}
    for s in kesh.strategii:
        arr, tk6 = G.pokazateli_konfigov(kesh, s, rf, np.arange(kesh.chislo_konfig(s)), po_bumagam=True)
        np.save(Path(vyhod) / f"nizhnyaya_{s}.npy", arr)
        mas[s] = arr
        for j, k in enumerate(G.KOLONKI6):
            svod.append({"strategiya": s, "pokazatel": k, "konfiguracij": len(arr), **G.kvantili(arr[:, j])})
        for t, a in tk6.items():
            po_tk.append({"strategiya": s, "ticker": t, **dict(zip(G.KOLONKI6, a.mean(axis=0))),
                          "dolya_konf_sharpe_polozh": float((a[:, 0] > 0).mean())})
    zapis(pd.DataFrame(svod), "m_nizhnyaya_granica.csv")
    zapis(pd.DataFrame(po_tk), "m_nizhnyaya_po_bumagam.csv")
    return mas


def _stroka(imya, frames, rf, celi):
    z = M.pokazateli(frames, rf)
    otkl, m, pl = M.mera(z, celi)
    return z, otkl, m, pl, [{"stroka": imya, "strategiya": s, **dict(zip(M.POKAZ, z[s])), "mera": m, "planka": pl}
                            for s in ("S5", "S6")]


def potolki(kesh, rf, celi, mas):
    """Пункт 3: лучшие постоянные параметры на 2022–2025 задним числом: (а) лучшая у бумаги, (б) лучший ансамбль 10, (в) общая."""
    rows = []
    for kod, imya in (("a", "потолок (а): своя лучшая конфигурация"), ("b", "потолок (б): свой лучший ансамбль 10"),
                      ("v", "потолок (в): одна лучшая общая конфигурация")):
        frames, opis = {}, {}
        for s, sn in M.STRAT:
            if kod == "v":
                cb = int(np.lexsort((np.arange(len(mas[s])), -mas[s][:, 0]))[0])
                cfg = {t: [cb] for t in kesh.tikery}
            else:
                cfg = {t: G.luchshie_po_bumage(kesh, s, t, 1 if kod == "a" else 10) for t in kesh.tikery}
            opis[s] = cfg
            frames[s] = M.tablica_pozicij(kesh, G.itog_pozicij(kesh, s, cfg), sn, imya)
        z, otkl, m, pl, r = _stroka(imya, frames, rf, celi)
        rows += r
        M.zapisat_reestr({"potolok": kod, "chestnyj": False, "konfiguracii": opis}, z, otkl, m, pl, KRUG)
    return zapis(pd.DataFrame(rows), "m_potolki.csv")


def etalony(kesh, rf, celi, processy):
    """Пункт 4 и 7: «как в диссертации, окно до T» и «окно включает год» движком; V0, V1 листа L7 на той же ставке."""
    poz = pd.read_parquet(L7 / "pozicii_A_varianty.parquet")
    rows, vremya, e1 = [], {}, None
    for imya, v in (("E1 движок: окно до T (честный)", {}), ("E2 движок: окно включает год (нечестный)",
                                                        {"nechestnoe_okno": True})):
        t0 = time.time()
        r = M.schitat(kesh, v, rf, celi, KRUG, imya=imya, processy=processy)
        vremya[imya] = time.time() - t0
        e1 = r["tablicy"] if e1 is None else e1
        rows += [{"stroka": imya, "strategiya": s, **dict(zip(M.POKAZ, r["pokazateli"][s])), "mera": r["mera"],
                  "planka": r["planka"]} for s in ("S5", "S6")]
    for var, imya in (("V1", "V1 L7: ступенчатый отбор до 1 января Y (исходный код)"),
                      ("V0", "V0 L7: окно включает год (исходный код)")):
        fr = {s: poz[(poz["variant"] == var) & (poz["strategy"] == sn)] for s, sn in M.STRAT}
        rows += _stroka(imya, fr, rf, celi)[4]
    zapis(pd.DataFrame(rows), "m_etalony.csv")
    zapis(pd.DataFrame([{"vyzov": k, "sekund": v} for k, v in vremya.items()]), "m_vremya_dvizhka.csv")
    return rows, vremya, e1


def pustye_yachejki(rf):
    """Пункт 7: показатели варианта V1 L7 («честный сейчас») на ключевой ставке; Шарп на ряде диссертации — из l7_svod."""
    poz = pd.read_parquet(L7 / "pozicii_A_varianty.parquet")
    svod = pd.read_csv(TABL / "l7_svod.csv")
    rows = []
    zz = M.pokazateli({s: poz[(poz["variant"] == "V1") & (poz["strategy"] == sn)] for s, sn in M.STRAT}, rf)
    for s, _ in M.STRAT:
        z = zz[s]
        rd = svod[(svod["variant"] == "V1") & (svod["strategiya"] == s) & (svod["period"] == "P1")]
        rows.append({"strategiya": s, **dict(zip(M.POKAZ, z)),
                     "sharpe_ew_stavka_dissertacii": float(rd["sharpe_ew"].iloc[0]) if len(rd) else np.nan})
    return zapis(pd.DataFrame(rows), "m_pustye_yachejki.csv")


def ustojchivost(vyhod, kesh, processy):
    zad = [(str(vyhod), s, t) for s in kesh.strategii for t in kesh.tikery]
    with mp.get_context("spawn").Pool(processy) as p:
        res = p.map(U._rab, zad)
    ust = pd.DataFrame([r for u, _ in res for r in u])
    sd = pd.DataFrame([r for _, d in res for r in d])
    zapis(ust, "m_ustojchivost_po_bumagam.csv")
    zapis(sd, "m_sdelki_konfiguracij.csv")
    kol = [c for c in ust.columns if c not in ("strategiya", "ticker", "god", "komissiya")]
    zapis(ust.groupby(["strategiya", "komissiya"])[kol].mean().reset_index(), "m_ustojchivost_svodka.csv")
    return ust, sd


def sdelki_ansamblya(kesh, sd):
    """Пункт 6: сделки ансамбля E1 за 2022–2025 и числа: стандартная ошибка Шарпа конфигурации на окне."""
    rows = []
    for s, g in sd.groupby("strategiya"):
        n = g["dnej_okna"].median()
        rows.append({"strategiya": s, "dnej_okna_mediana": n, "se_sharpe_goda_iid": float(np.sqrt(252.0 / n)),
                     "vhodov_na_okne_mediana_konfiguracij": float(g["okno_mediana"].median()),
                     "dolya_konf_menshe_5": float(g["okno_konf_menshe_5"].sum() / (len(g) * kesh.chislo_konfig(s))),
                     "dolya_konf_menshe_10": float(g["okno_konf_menshe_10"].sum() / (len(g) * kesh.chislo_konfig(s))),
                     "dolya_konf_menshe_20": float(g["okno_konf_menshe_20"].sum() / (len(g) * kesh.chislo_konfig(s))),
                     "vhodov_desyatki_proshlogo_mediana": float(g["desyatka_proshlogo_vhodov_mediana"].median()),
                     "se_sharpe_na_sdelku": float(1.0 / np.sqrt(max(g["desyatka_proshlogo_vhodov_mediana"].median(), 1.0)))})
    return zapis(pd.DataFrame(rows), "m_sdelki_vyvod.csv")


def vhody_pozicij(nabory):
    """Сделки (входы из нуля) ансамбля по бумагам за период печати; nabory = {имя: {S5: таблица, S6: таблица}}."""
    rows = []
    for imya, frames in nabory.items():
        for s, f in frames.items():
            f = f[f["date"] <= O.P1_END]
            for t, g in f.groupby("ticker"):
                a = g.sort_values("date")["position"].abs().values > 0
                rows.append({"nabor": imya, "strategiya": s, "ticker": t, "vhodov_2022_2025": int((a[1:] & ~a[:-1]).sum()),
                             "dnej_v_pozicii": int(a.sum())})
    return zapis(pd.DataFrame(rows), "m_sdelki_ansambl.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vyhod", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--processy", type=int, default=4)
    ap.add_argument("--stavka", default=None)
    a = ap.parse_args()
    kesh, rf, celi = Kesh(a.vyhod), M.stavka_klyuchevaya(a.stavka), M.prochitat_celi()
    t0 = time.time()
    mas = nizhnyaya(kesh, rf, a.vyhod)
    print(f"нижняя граница: {time.time() - t0:.0f} с", flush=True)
    potolki(kesh, rf, celi, mas)
    print(f"потолки: {time.time() - t0:.0f} с", flush=True)
    rows, vremya, e1 = etalony(kesh, rf, celi, a.processy)
    print(f"эталоны: {time.time() - t0:.0f} с; время движка {vremya}", flush=True)
    pustye_yachejki(rf)
    ust, sd = ustojchivost(a.vyhod, kesh, a.processy)
    sdelki_ansamblya(kesh, sd)
    poz = pd.read_parquet(L7 / "pozicii_A_varianty.parquet")
    vhody_pozicij({"V1 L7": {s: poz[(poz["variant"] == "V1") & (poz["strategy"] == sn)] for s, sn in M.STRAT},
                   "E1 движок": e1})
    print(f"готово за {time.time() - t0:.0f} с")
    print(json.dumps(vremya, ensure_ascii=False))


if __name__ == "__main__":
    main()
