"""Таблицы разбора потерь Г7п (Z18): девять срезов (full, full без 2022, т2019 × h1, h5, h22) → csv в `docs/plany/gibrid/razbor/`.

Проценты — в процентах (не доли). Все «нижние границы» — задним числом, не прогноз. Реестры попыток и открытий не затрагиваются.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import puti
from . import razbor_dannye as rd
from . import razbor_yadro as ya

DIR = puti.REPO / "docs/plany/gibrid/razbor"
FMT = "%.10g"
ODIN_N = 40
ODIN_SREZY = ("T2019", "bez2022")
FLAGI_ODIN = ("gap_tp", "vyh_tp", "vyh_d", "posle_dlin", "div_okno", "cbr_okno", "skachok_d")


def cel_dlya(imya: str, h: int) -> float:
    """Цель владельца; для full без 2022 — цель full (справочно: цели для этого среза нет)."""
    return rd.CELI[("T2019" if imya == "T2019" else "full", h)]


def _iso(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def _kl(imya, h) -> dict:
    return {"srez": imya, "h": h}


def t_koncentraciya(d, imya, h) -> list:
    m, mk = ya.m17(d), ya.maski_skachkov(d)
    rows = [{**_kl(imya, h), "kategoriya": r["kategoriya"], "n": r["n"], "dolya_pct": 100 * r["dolya"], "m17": m, "m17_bez": r["m17_bez"]}
            for r in ya.koncentraciya(d)]
    for im, mm, n in (("даты общих событий", mk["data_sob"], len(mk["dat_sob"])), ("одиночные скачки", mk["odin"], int(mk["odin"].sum()))):
        rows.append({**_kl(imya, h), "kategoriya": im, "n": n, "dolya_pct": 100 * d.loc[mm, "vklad"].sum() / m, "m17": m, "m17_bez": ya.bez(d, mm)})
    return rows


def t_top30(d, imya, h) -> list:
    m, t = ya.m17(d), ya.po_datam(d).head(30).reset_index()
    return [{**_kl(imya, h), "rang": i + 1, "data_prognoza": _iso(r.date), "data_celi": _iso(r.tp), "vklad": r.vklad, "dolya_pct": 100 * r.vklad / m,
             "n_bumag": r.n_bumag, "n_r_gt3": r.n_r3} for i, r in enumerate(t.itertuples())]


def t_korziny(d, imya, h) -> list:
    return [{**_kl(imya, h), "korzina": r["korzina"], "n": r["n"], "dolya_strok_pct": 100 * r["dolya_strok"], "dolya_m17_pct": 100 * r["dolya_m17"]}
            for r in ya.korziny(d)]


def t_obshchee(d, imya, h) -> list:
    return [{**_kl(imya, h), "cel": cel_dlya(imya, h), **ya.obshchee_svoe(d)}]


def t_skachki(d, imya, h) -> list:
    s, mk = ya.skachki(d), ya.maski_skachkov(d)
    odin = d[mk["odin"]]
    row = {**_kl(imya, h), "n_dat": s["n_dat"], "n_dat_sob": s["n_dat_sob"], "n_skachki": s["n_skachki"], "dolya_skachki_pct": 100 * s["dolya_skachki"],
           "n_v_sob": s["n_v_sob"], "dolya_v_sob_pct": 100 * s["dolya_v_sob"], "n_odin": s["n_odin"], "dolya_odin_pct": 100 * s["dolya_odin"],
           "m17_bez_dat_sob": s["m17_bez_dat_sob"], "m17_bez_odin": s["m17_bez_odin"]}
    for f in FLAGI_ODIN:
        row[f"odin_{f}"] = int(odin[f].sum())
    izv = odin["gap_tp"] | odin["vyh_tp"] | odin["posle_dlin"]
    row["odin_izv_tp"] = int(izv.sum())
    row["odin_izv_tp_dolya_odin_pct"] = 100 * odin.loc[izv, "vklad"].sum() / odin["vklad"].sum() if len(odin) else float("nan")
    return [row]


def t_odinochnye(d, imya, h) -> list:
    m, mk = ya.m17(d), ya.maski_skachkov(d)
    d = d.assign(rv_med=d["rv"] / d.groupby("ticker")["rv"].transform("median"), f_med=d["f"] / d.groupby("ticker")["f"].transform("median"))
    top = d[mk["odin"]].sort_values("r", ascending=False, kind="mergesort").head(ODIN_N)
    return [{**_kl(imya, h), "rang": i + 1, "bumaga": r.ticker, "data_prognoza": _iso(r.date), "data_celi": _iso(r.tp), "r": r.r,
             "rv_k_med": r.rv_med, "f_k_med": r.f_med, "dolya_m17_pct": 100 * r.vklad / m, **{f: int(getattr(r, f)) for f in FLAGI_ODIN}}
            for i, r in enumerate(top.itertuples())]


def t_zaranee(d, imya, h) -> list:
    dist = ya.m17(d) - cel_dlya(imya, h)
    out = []
    for f in rd.FLAGI:
        e = ya.effekt_flaga(d, d[f])
        out.append({**_kl(imya, h), "flag": f, "n": e["n"], "dolya_strok_pct": 100 * e["dolya_strok"], "sred_s": e["sred_s"], "sred_bez": e["sred_bez"],
                    "dolya_m17_pct": 100 * e["dolya_m17"], "izb": e["izb"], "izb_k_D_pct": 100 * e["izb"] / dist if dist > 0 else float("nan")})
    return out


def t_gap_h22(d, imya, h) -> list:
    if h != 22:
        return []
    dist = ya.m17(d) - cel_dlya(imya, h)
    kat = (("tp — день гэпа", d["gap_tp"]), ("известен на d строго", d["gap_izv"]), ("известен на d мягко (рек. СД)", d["gap_izv_m"]),
           ("не известен на d никак", d["gap_tp"] & ~d["gap_izv_m"]), ("гэп в окне (d,tp], не в tp", d["div_okno"] & ~d["gap_tp"]))
    out = []
    for im, mm in kat:
        e = ya.effekt_flaga(d, mm)
        out.append({**_kl(imya, h), "kategoriya": im, "n": e["n"], "dolya_m17_pct": 100 * e["dolya_m17"], "sred_s": e["sred_s"], "sred_bez": e["sred_bez"],
                    "izb": e["izb"], "izb_k_D_pct": 100 * e["izb"] / dist if dist > 0 else float("nan")})
    return out


def t_bumagi(d, imya, h) -> list:
    t = ya.po_bumagam(d, cel_dlya(imya, h))
    return [{**_kl(imya, h), "bumaga": r.ticker, "n": r.n, "q": r.q, "izb": r.izb, "dolya_D_pct": 100 * r.dolya_D} for r in t.itertuples()]


def t_gody(d, imya, h) -> list:
    t = ya.po_godam(d, cel_dlya(imya, h))
    return [{**_kl(imya, h), "god": r.god, "n": r.n, "ves_pct": 100 * r.ves, "vklad": r.vklad, "sred": r.sred, "izb": r.izb, "dolya_D_pct": 100 * r.dolya_D}
            for r in t.itertuples()]


def t_chasti(d, imya, h) -> list:
    c = ya.chasti(d, cel_dlya(imya, h))
    pr = {f"p{i}_pct": (100 * c[f"p{i}"] / c["D"] if c["D"] > 0 else float("nan")) for i in (1, 2, 3, 4)}
    return [{**_kl(imya, h), **c, **pr}]


TABLICY = {
    "KONCENTRACIYA": t_koncentraciya, "TOP30_DAT": t_top30, "KORZINY": t_korziny, "OBSHCHEE_SVOE": t_obshchee, "SKACHKI": t_skachki,
    "ZARANEE": t_zaranee, "GAP_H22": t_gap_h22, "BUMAGI": t_bumagi, "GODY": t_gody, "CHASTI": t_chasti,
}


def postroit() -> dict:
    """Все таблицы по девяти срезам: имя → DataFrame (строки в порядке срезов full, bez2022, T2019 и горизонтов 1, 5, 22)."""
    rows = {k: [] for k in (*TABLICY, "SKACHKI_ODINOCHNYE")}
    for imya in rd.SREZY:
        for h in rd.HORIZONTY:
            d = rd.srez(imya, h)
            for k, f in TABLICY.items():
                rows[k] += f(d, imya, h)
            if imya in ODIN_SREZY:
                rows["SKACHKI_ODINOCHNYE"] += t_odinochnye(d, imya, h)
    return {k: pd.DataFrame(v) for k, v in rows.items()}


def sha_vhodov() -> pd.DataFrame:
    """sha256 прочитанных входов (заполняется чтением в `rd.SHA_LOG`)."""
    return pd.DataFrame(sorted(rd.SHA_LOG.items()), columns=["fajl", "sha256"])


def tekst(t: pd.DataFrame) -> str:
    return t.to_csv(index=False, float_format=FMT, lineterminator="\n")


def zapisat(tabl: dict, papka: Path = DIR) -> None:
    papka.mkdir(parents=True, exist_ok=True)
    for k, t in tabl.items():
        (papka / f"{k}.csv").write_text(tekst(t), encoding="utf-8")


def sverit(tabl: dict, papka: Path = DIR) -> list:
    """Список таблиц, не совпавших с файлами (пусто — всё совпало)."""
    bad = []
    for k, t in tabl.items():
        p = papka / f"{k}.csv"
        if not p.exists() or p.read_text(encoding="utf-8") != tekst(t):
            bad.append(k)
    return bad
