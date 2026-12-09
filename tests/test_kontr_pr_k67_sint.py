"""K67: синтетический каталог готовых файлов пары S1/S2 (без цен) для тестов `para_paket_tekst`; сами тесты — в `test_kontr_pr_k67_tekst.py` и `_chasti.py`."""
import numpy as np
import pandas as pd

CELI = {"S1": (2.00, 4.3, 6.0, 57.1), "S2": (1.98, 4.4, 4.8, 58.8)}
KL = ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct", "pribylnyh_pct")
SREZY = ("osnovnoj", "2022_2025", "razrabotka")
TIKERY = ["AAA", "BBB", "CCC"]
S1, S2 = "XA01", "XB02"
STROKI = ["vesa_x", "vse_vesa", "bez_rezhima", "vhod_pozzhe", "bez_dividendov"]
KAPITAL = ["kapital_10_10", "kapital_10_25", "kapital_50_10", "kapital_50_25", "kapital_100_10", "kapital_100_25"]
ZAEM = ["zaem_5", "zaem_10", "zaem_15", "zaem_20", "zaem_30", "zaem_50"]


def ne_vypolneny(r):
    """Независимая от пакета проверка: «S1_prosadka_pct;…» — цели, которые хуже `CELI` (просадка — больше цели)."""
    out = []
    for s in ("S1", "S2"):
        for k, c in zip(KL, CELI[s]):
            v = r[f"{s}_{k}"]
            if (v > c) if k == "prosadka_pct" else (v < c):
                out.append(f"{s}_{k}")
    return ";".join(out)


def stroka(imya, srez, sdvig=0.0, **kw):
    """Строка показателей: у основной на цели и чуть лучше; `sdvig` > 0 ухудшает все показатели пропорционально."""
    r = {"imya": imya, "srez": srez}
    for s in ("S1", "S2"):
        for k, c in zip(KL, CELI[s]):
            r[f"{s}_{k}"] = c * (1 + sdvig) if k == "prosadka_pct" else c * (1 - sdvig) + 0.01
    r.update(sdelok_S1=100, sdelok_S2=90, mera=sdvig * 100, planka=2 if sdvig else 6)
    r.update(kw)
    r["ne_vypolneny"] = ne_vypolneny(r)
    return r


def tablica_strok(imena, **kw):
    """Строки imena × 3 среза: сдвиг растёт с номером строки."""
    return pd.DataFrame([stroka(i, z, sdvig=0.02 * j, **kw) for j, i in enumerate(imena, 1) for z in SREZY])


def zaem():
    rows = []
    for j, i in enumerate(ZAEM, 1):
        for z in SREZY:
            for sch in ("a", "b"):
                r = stroka(i, z, sdvig=0.0 if sch == "a" else 0.01 * j)
                r.update(schet=sch, uroven_pct=j)
                rows.append(r)
    for z in SREZY:
        r = stroka("zaem_porog", z)
        r.update(schet="b", uroven_pct=0, porog_r_pct=1.5, porog_cel="S2_prosadka_pct")
        rows.append(r)
    t = pd.DataFrame(rows)
    for s, (kn, vk, rn) in (("S1", (10, 1.5, 200.0)), ("S2", (9, 1.2, 250.0))):
        t[f"korotkih_{s}"], t[f"korotkih_s_nochami_{s}"], t[f"vklad_korotkih_pct_{s}"], t[f"r_nulya_pct_{s}"] = kn, 0, vk, rn
    return t


def kapital():
    t = tablica_strok(KAPITAL)
    for s in ("S1", "S2"):
        t[f"n_sdelok_{s}"], t[f"dolya_f_menshe_1_{s}"], t[f"sredn_f_{s}"] = 50, 0.4, 0.7
    return t


def bez_bumagi():
    rows = [stroka(f"bez_{t}", z, sdvig=0.01 * j) for j, t in enumerate(TIKERY, 1) for z in SREZY[:2]]
    return pd.DataFrame(rows)


def butstrap():
    rows = []
    for z, dn in (("osnovnoj", 5), ("2022_2025", 4)):
        r = {"srez": z, "oba_dolya_gt0": 0.9, "oba_dolya_ne_nizhe_celi": 0.4, "dnej": dn, "povtorov": 100, "blok": 3, "zerno": 7}
        for s in ("S1", "S2"):
            r.update({f"{s}_sharpe": 2.0, f"{s}_se": 0.4, f"{s}_p2_5": 1.2, f"{s}_p97_5": 2.9, f"{s}_dolya_gt0": 0.95, f"{s}_dolya_ne_nizhe_celi": 0.5})
        rows.append(r)
    return pd.DataFrame(rows)


def gody():
    rows = []
    for p, dn in (("2022", 3), ("2023", 3), ("2024", 3), ("2025", 3), ("2026_01_02", 2)):
        r = {"period": p}
        for s in ("S1", "S2"):
            r.update({f"{s}_sharpe_izbytochnyj": 1.5, f"{s}_dohodnost_pct": 5.0, f"{s}_prosadka_pct": 1.0, f"{s}_dohodnost_otrezok_pct": 5.0 if p != "2026_01_02" else 5.0 * 34 / 365.25, f"{s}_dnej": dn})
        rows.append(r)
    return pd.DataFrame(rows)


def sdelki():
    """Сделки: S1 и S2 делят часть ключей; одна сделка на дату после 2025 (не входит в 22-25)."""
    k = ("period", "strategiya", "chlen", "bumaga", "storona", "data_vhoda", "data_vyhoda", "prichina_vyhoda", "do_perioda")
    rows = [("osnovnoj", "S1", "BF02:S1", "AAA", "korotkaya", "2022-03-01", "2022-03-01", "цель", 0), ("osnovnoj", "S2", "BF02:S2", "AAA", "korotkaya", "2022-03-01", "2022-03-01", "время", 0),
            ("osnovnoj", "S1", "AY06:S1", "BBB", "dlinnaya", "2022-05-02", "2022-05-04", "время", 0), ("osnovnoj", "S2", "AY06:S2", "BBB", "dlinnaya", "2022-05-02", "2022-05-04", "время", 0),
            ("osnovnoj", "S2", "BF02:S2", "CCC", "dlinnaya", "2026-01-12", "2026-01-12", "иное", 0), ("osnovnoj", "S1", "BF02:S1", "CCC", "korotkaya", "2023-01-12", "2023-01-12", "цель", 0),
            ("razrabotka", "S1", "BF02:S1", "AAA", "korotkaya", "2020-03-01", "2020-03-01", "цель", 0), ("razrabotka", "S1", "BF02:S1", "AAA", "korotkaya", "2020-03-02", "2020-03-02", "цель", 1)]
    return pd.DataFrame(rows, columns=k)


def ryady():
    """Торговый ряд: S = избыточный + ставка; три дня 2025, один 2026 (вне 22-25) и разработка."""
    rng = np.random.default_rng(5)
    d = ["2022-01-03", "2023-01-03", "2024-01-03", "2025-01-03", "2026-01-12"]
    rows = []
    for s_per, dates in (("osnovnoj", d), ("razrabotka", ["2020-01-03", "2020-01-04"])):
        for x in dates:
            r = {"data": x, "period": s_per, "stavka_dnya": 0.0002}
            for s in ("S1", "S2"):
                e = float(rng.normal(0.001, 0.01))
                r.update({f"{s}": e + 0.0002, f"{s}_torg": e, f"{s}_izb": e})
            rows.append(r)
    return pd.DataFrame(rows)


def krugi(kat):
    """Два круга: KRUG_1 — 2 варианта × 2 исполнения, KRUG_2 — 1 × 2; открытия: XA01, XB02 (круг 2); просмотры: по XA01 (круг 2) и пара по XB02."""
    for n, vs in ((1, ["V1", "V2"]), (2, [S1])):
        pd.DataFrame([(v, i) for v in vs for i in ("zakrytie_t", "otkrytie_t1")], columns=["variant", "ispolnenie"]).to_csv(kat / f"KRUG_{n}.csv", index=False)
    pd.DataFrame({"variant": [S1, S2], "krug_razrabotki": [2, 2]}).to_csv(kat / "SVOD_OTKRYTIJ.csv", index=False)
    pd.DataFrame({"variant": [S1, S2]}).to_csv(kat / "VOROTA_REESTR.csv", index=False)
    pd.DataFrame([(S1, "bez_bumagi", "x", "t", "k1", "d1"), (S1, "pereschet_stavki", "x", "t", "k1", "d1"), (S2, "para_stroka", "x", "t", "k1", "d1"),
                  (S2, "para_sdvig", "x", "t", "k2", "d1"), (S2, "para", "x", "t", "k1", "d1")], columns=["variant", "vid", "chto", "vremya", "sha_koda", "sha_dannyh"]).to_csv(kat / "PROSMOTRY.csv", index=False)
    (kat / "OTCHET_2.md").write_text("2. DSR\nN = попыток 6; N = открытий 2; V дневных Шарпов = 4.000e-03\n", encoding="utf-8")
    (kat / "KRUGI.md").write_text("| Попыток на разработке | 6 |\n| Открытий | 2 |\n| Просмотров открытого периода | 9 |\n", encoding="utf-8")


def katalog(kat):
    """Полный набор файлов пары XA01 / XB02 в каталоге kat."""
    p = f"PARA_{S1}_{S2}_"
    tablicy = {"paket_stroki": pd.concat([pd.DataFrame([stroka("osnovnaya", z) for z in SREZY]), tablica_strok(STROKI)]), "paket_kapital": kapital(), "paket_zaem": zaem(),
               "paket_bez_bumagi": bez_bumagi(), "paket_sdvig": tablica_strok(["okno_15", "okno_25"]).query("srez != 'razrabotka'"), "paket_butstrap": butstrap(), "paket_gody": gody(),
               "sdelki_podrobno": sdelki(), "ryady": ryady()}
    for imya, t in tablicy.items():
        t.to_csv(kat / f"{p}{imya}.csv", index=False)
    krugi(kat)
    (kat / "PARA_PAKET_do_scheta.md").write_text(f"- S1 = сборка {S1}, сторона S1: 1,0 · BF02\n- S2 = сборка {S2}, сторона S2: 1,0 · BF02\n", encoding="utf-8")
    return kat
