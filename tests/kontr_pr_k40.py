"""K40: помощник тестов — придуманные `{e: Rezultat}` движка (разные ряды S1 и S2), синтетический каталог ворот для пар. Только синтетика; открытый период не читается."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from moex_volatility.kontr.pravila import pokazateli, pokazateli_schet as ps, variant

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
ZAKR, SLED = "zakrytie_t", "otkrytie_t1"
KAL = (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-02-03"))


def stavka0(daty):
    return np.zeros(len(daty)), np.zeros(len(daty))


def _rs(seed, dni, mu, bumagi=variant.BUMAGI, sdelok=60):
    rng = np.random.default_rng(seed)
    T = len(dni)
    ry = {t: {"dni": dni, "net": rng.normal(mu, 0.01, T), "q": np.full(T, 0.5), "poz": np.full(T, 0.5)} for t in bumagi}
    let = pokazateli.let_perioda(*KAL)
    port, met = pokazateli.portfel_ryadov(ry, tuple(bumagi), stavka0, let)
    return ps.RezStr(port, met, pokazateli.shest(port, met, let), np.zeros((sdelok, 4)), {t: np.zeros((1, 4)) for t in bumagi}, tuple(bumagi), ry), let


def rez_sint(seed1=1, seed2=2, start="2022-01-03", T=80, mu=0.0005, sdelok=60):
    """{e: Rezultat}: у S1 и S2 разные ряды (зёрна), одинаковые даты; исполнение e = 1 — ряды сдвинуты зерном на 100 (другие числа)."""
    dni = pd.bdate_range(start, periods=T).values.astype("datetime64[D]")
    out = {}
    for e in (0, 1):
        r1, let = _rs(seed1 + 100 * e, dni, mu, sdelok=sdelok)
        r2, _ = _rs(seed2 + 100 * e, dni, mu, sdelok=sdelok)
        out[e] = ps.Rezultat(e, "синтетика", r1, r2, 1.0, {}, "kalendarnaya", KAL, let)
    return out


def karta(tf="1d"):
    return {"id": "T", "dividendy": True, "den": "osnovnaya",
            **{s: {"tf_signala": tf, "tf_vhoda": tf, "sessii": "osnovnaya", "napravleniya": "dlinnye",
                   "vhod": {"okno": 50, "porog": 2.0, "razvorot": False, "baza": "otnositelno_indeksa"},
                   "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "atr_okno": 14, "pauza": 0, "max_bar": 5},
                   "parametry": {"rezhim": "postoyannye"}} for s in ("S1", "S2")}}


def katalog_par(tmp_path, varianty, tf=None):
    """Каталог входов для пары: `varianty` = {id: (tf, {(srez, ispolnenie): (S1-значения, S2-значения)})}; значения — словари шести показателей и числа сделок.
    Пишет `varianty/<id>.json`, `SVOD_OTKRYTIJ.csv`, `VOROTA_STAVKA.csv` (пустая: варианты «после смены ряда»), `VOROTA_<id>.csv`."""
    (tmp_path / "varianty").mkdir()
    svod, vor = [], {}
    for i, (vid, (tfi, zn)) in enumerate(varianty.items()):
        k = karta(tfi)
        k["id"] = vid
        (tmp_path / "varianty" / f"{vid}.json").write_text(json.dumps(k), encoding="utf-8")
        svod.append((vid, 1))
        rows = []
        for (srez, e), (a, b) in zn.items():
            row = {"variant": vid, "ispolnenie": e, "srez": srez}
            row.update({f"S1_{k}": a[k] for k in ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct", "pribylnyh_pct")})
            row.update({f"S2_{k}": b[k] for k in ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct", "pribylnyh_pct")})
            row.update({"sdelok_vsego_S1": a["sdelok"], "sdelok_vsego_S2": b["sdelok"], "mera": 0.0, "planka": 0})
            for k in ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka"):
                row[k + "_prezhnyaya_stavka"] = row[k]
            rows.append(row)
        pd.DataFrame(rows).to_csv(tmp_path / f"VOROTA_{vid}.csv", index=False)
    pd.DataFrame(svod, columns=["variant", "krug_razrabotki"]).to_csv(tmp_path / "SVOD_OTKRYTIJ.csv", index=False)
    pd.DataFrame(columns=["variant", "opredelenie", "ispolnenie", "period", "shkala", "S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka",
                          "S1_sharpe_izbytochnyj_prezhnyaya_stavka", "S2_sharpe_izbytochnyj_prezhnyaya_stavka", "mera_prezhnyaya_stavka",
                          "planka_prezhnyaya_stavka"]).to_csv(tmp_path / "VOROTA_STAVKA.csv", index=False)
    return tmp_path


def znach(sharpe, dohod, prosadka, pribyl, sdelok=100):
    return {"sharpe_izbytochnyj": sharpe, "dohodnost_pct": dohod, "prosadka_pct": prosadka, "pribylnyh_pct": pribyl, "sdelok": sdelok}


def istochnik(sha="dd0", kod="kk1"):
    return SimpleNamespace(sha_dannyh=lambda: sha, sha_koda=lambda: kod, TOKEN_ENV="KONTR_VOROTA_TOKEN")
