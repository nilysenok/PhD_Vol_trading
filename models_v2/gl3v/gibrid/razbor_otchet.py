"""Таблицы отчёта разбора потерь Г7п (Z18): блоки `<!-- T:имя -->` в `OTCHET.md` строятся из csv и сверяются в `razbor --check`.

Ширина строки таблицы ≤ 60 знаков. «—» — значение не определено (расстояние до цели ≤ 0 или флага в срезе нет).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import puti

DIR = puti.REPO / "docs/plany/gibrid/razbor"
OTCHET = DIR / "OTCHET.md"
SHIRINA = 60
IM = {"full": "full", "T2019": "т2019", "bez2022": "-2022"}
ORDER = (("full", "T2019", "bez2022"), (1, 5, 22))
_RE = re.compile(r"<!-- T:(\w+) -->\n```\n(.*?)\n```\n<!-- /T -->", re.S)


def _csv(name: str, papka: Path = DIR) -> pd.DataFrame:
    return pd.read_csv(papka / f"{name}.csv")


def _f(x, n=4) -> str:
    return "—" if pd.isna(x) else f"{x:.{n}f}"


def _tabl(zag: list, rows: list) -> str:
    """Выровненная таблица: первый столбец влево, остальные вправо; строка ≤ 60 знаков."""
    cols = list(zip(zag, *rows))
    w = [max(len(str(x)) for x in c) for c in cols]
    out = []
    for r in [zag, *rows]:
        s = " ".join((str(x).ljust(w[i]) if i == 0 else str(x).rjust(w[i])) for i, x in enumerate(r))
        if len(s) > SHIRINA:
            raise ValueError(f"строка таблицы {len(s)} знаков > {SHIRINA}: {s}")
        out.append(s)
    return "\n".join(out)


def _po_srezam(t: pd.DataFrame, srezy=ORDER[0]):
    for s in srezy:
        for h in ORDER[1]:
            yield s, h, t[(t["srez"] == s) & (t["h"] == h)]


def b_chasti(p: Path) -> str:
    rows = []
    for s, h, g in _po_srezam(_csv("CHASTI", p)):
        c = g.iloc[0]
        rows.append([IM[s], h, _f(c.m17), f"{c.cel:.3f}", _f(c.D), *[_f(c[f"p{i}_pct"], 1) for i in (1, 2, 3, 4)]])
    return _tabl(["срез", "h", "М17", "цель", "D", "(i)%", "(ii)%", "(iii)%", "(iv)%"], rows)


def b_snizheniya(p: Path) -> str:
    rows = []
    for s, h, g in _po_srezam(_csv("CHASTI", p)):
        c = g.iloc[0]
        rows.append([IM[s], h, *[_f(c[k]) for k in ("R1", "R2", "R3", "s1", "s2", "s3", "M3")]])
    return _tabl(["срез", "h", "R1", "R2", "R3", "s1", "s2", "s3", "M3"], rows)


def b_granicy(p: Path) -> str:
    rows = []
    for s, h, g in _po_srezam(_csv("OBSHCHEE_SVOE", p)):
        c = g.iloc[0]
        rows.append([IM[s], h, _f(c.m17), _f(c.a_opt), _f(c.b_opt), _f(c.v_opt), f"{c.cel:.3f}"])
    return _tabl(["срез", "h", "М17", "а", "б", "в", "цель"], rows)


def b_granicy_log(p: Path) -> str:
    rows = []
    for s, h, g in _po_srezam(_csv("OBSHCHEE_SVOE", p)):
        c = g.iloc[0]
        rows.append([IM[s], h, _f(c.m17), _f(c.a_log), _f(c.b_log), _f(c.v_log), _f(c.sred_lnr, 3), _f(c.sd_c, 3), _f(c.sd_eps, 3)])
    return _tabl(["срез", "h", "М17", "а лог", "б лог", "в лог", "ср.lnr", "sd общ", "sd шум"], rows)


def b_koncentraciya(p: Path) -> str:
    k = _csv("KONCENTRACIYA", p)
    rows = []
    for s, h, g in _po_srezam(k):
        d = g.set_index("kategoriya")["dolya_pct"]
        rows.append([IM[s], h, *[_f(d[x], 1) for x in ("1 дат", "5 дат", "10 дат", "22 дат", "1% строк", "даты общих событий")]])
    return _tabl(["срез", "h", "1д", "5д", "10д", "22д", "1%стр", "соб.дат"], rows)


def b_bez_dat(p: Path) -> str:
    k = _csv("KONCENTRACIYA", p)
    rows = []
    for s, h, g in _po_srezam(k):
        d = g.set_index("kategoriya")["m17_bez"]
        rows.append([IM[s], h, _f(g["m17"].iloc[0]), *[_f(d[x]) for x in ("10 дат", "22 дат", "1% строк", "даты общих событий", "одиночные скачки")]])
    return _tabl(["срез", "h", "М17", "без10д", "без22д", "без1%", "безсоб", "безодин"], rows)


def b_zanizhenie(p: Path) -> str:
    k = _csv("KORZINY", p)
    rows = []
    for s, h, g in _po_srezam(k):
        d = g.set_index("korzina")["dolya_m17_pct"]
        rows.append([IM[s], h, _f(d["r>1 занижение"], 1), _f(d["r<1 завышение"], 1), *[_f(d[x], 1) for x in ("<0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">4")]])
    return _tabl(["срез", "h", "r>1", "r<1", "<.25", ".25-.5", ".5-1", "1-2", "2-4", ">4"], rows)


def b_korziny_n(p: Path) -> str:
    k = _csv("KORZINY", p)
    rows = []
    for s, h, g in _po_srezam(k):
        d = g.set_index("korzina")["n"]
        rows.append([IM[s], h, *[int(d[x]) for x in ("<0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">4")]])
    return _tabl(["срез", "h", "<.25", ".25-.5", ".5-1", "1-2", "2-4", ">4"], rows)


def b_skachki(p: Path) -> str:
    rows = []
    for s, h, g in _po_srezam(_csv("SKACHKI", p)):
        c = g.iloc[0]
        rows.append([IM[s], h, int(c.n_skachki), _f(c.dolya_skachki_pct, 1), int(c.n_dat_sob), int(c.n_v_sob), _f(c.dolya_v_sob_pct, 1), int(c.n_odin), _f(c.dolya_odin_pct, 1)])
    return _tabl(["срез", "h", "r>3", "%М17", "датсоб", "всоб", "%соб", "одиноч", "%один"], rows)


def b_skachki_flagi(p: Path) -> str:
    rows = []
    for s, h, g in _po_srezam(_csv("SKACHKI", p)):
        c = g.iloc[0]
        rows.append([IM[s], h, int(c.n_odin), int(c.odin_gap_tp), int(c.odin_vyh_tp), int(c.odin_posle_dlin), int(c.odin_izv_tp), _f(c.odin_izv_tp_dolya_odin_pct, 1)])
    return _tabl(["срез", "h", "одиноч", "гэп", "вых.сес", "послед", "любой", "%потери"], rows)


def b_odin40(p: Path) -> str:
    o = _csv("SKACHKI_ODINOCHNYE", p)
    rows = []
    for s, h, g in _po_srezam(o, ("T2019", "bez2022")):
        rows.append([IM[s], h, _f(g["dolya_m17_pct"].sum(), 1), _f(g["rv_k_med"].median(), 1), _f(g["f_k_med"].median(), 2),
                     *[int(g[f].sum()) for f in ("gap_tp", "vyh_tp", "posle_dlin", "cbr_okno", "skachok_d")]])
    return _tabl(["срез", "h", "%М17", "rv/мед", "f/мед", "гэп", "вых", "послед", "цбр", "скач.d"], rows)


def b_zaranee(p: Path) -> str:
    z = _csv("ZARANEE", p)
    rows = []
    for s in ("full", "T2019"):
        for h in ORDER[1]:
            for f in ("gap_tp", "gap_neizv", "gap_neizv_m", "vyh_tp", "posle_dlin", "skachok_d", "ryn_vyshe"):
                c = z[(z["srez"] == s) & (z["h"] == h) & (z["flag"] == f)].iloc[0]
                rows.append([IM[s], h, f, int(c.n), _f(c.sred_s, 3), _f(c.sred_bez, 3), _f(c.dolya_m17_pct, 1), _f(c.izb), _f(c.izb_k_D_pct, 0)])
    return _tabl(["срез", "h", "флаг", "n", "ср.с", "ср.без", "%М17", "избыток", "%D"], rows)


def b_zaranee_bez(p: Path) -> str:
    z = _csv("ZARANEE", p)
    rows = []
    for h in ORDER[1]:
        for f in ("gap_tp", "gap_neizv", "vyh_tp", "posle_dlin"):
            c = z[(z["srez"] == "bez2022") & (z["h"] == h) & (z["flag"] == f)].iloc[0]
            rows.append([IM["bez2022"], h, f, int(c.n), _f(c.sred_s, 3), _f(c.sred_bez, 3), _f(c.dolya_m17_pct, 1), _f(c.izb)])
    return _tabl(["срез", "h", "флаг", "n", "ср.с", "ср.без", "%М17", "избыток"], rows)


def b_gap22(p: Path) -> str:
    g = _csv("GAP_H22", p)
    kr = {"tp — день гэпа": "tp-гэп", "известен на d строго": "строго", "известен на d мягко (рек. СД)": "мягко", "не известен на d никак": "неизв.",
          "гэп в окне (d,tp], не в tp": "в окне"}
    rows = [[IM[r.srez], kr[r.kategoriya], int(r.n), _f(r.dolya_m17_pct, 2), _f(r.sred_s, 3), _f(r.sred_bez, 3), _f(r.izb), _f(r.izb_k_D_pct, 1)] for r in g.itertuples()]
    return _tabl(["срез", "кат.", "n", "%М17", "ср.с", "ср.без", "избыток", "%D"], rows)


def b_bumagi(p: Path) -> str:
    b = _csv("BUMAGI", p)
    rows = []
    for s, h, g in _po_srezam(b, ("full", "T2019")):
        if g["dolya_D_pct"].isna().all():
            rows.append([IM[s], h, "цель взята: D ≤ 0"])
            continue
        top = g.sort_values("dolya_D_pct", ascending=False).head(5)
        rows.append([IM[s], h, " ".join(f"{x.bumaga} {x.dolya_D_pct:.0f}" for x in top.itertuples()) + f" >0:{int((g['izb'] > 0).sum())}"])
    return _tabl(["срез", "h", "5 бумаг, % расстояния D"], rows)


def b_gody(p: Path) -> str:
    g = _csv("GODY", p)
    f = g[g["srez"] == "full"]
    rows = []
    for god in sorted(f["god"].unique()):
        x = f[f["god"] == god].set_index("h")
        rows.append([god, *[_f(x.loc[h, "izb"]) for h in ORDER[1]], *[_f(x.loc[h, "dolya_D_pct"], 0) for h in (5, 22)]])
    return _tabl(["год", "izb h1", "izb h5", "izb h22", "%D h5", "%D h22"], rows)


def b_top5(p: Path) -> str:
    t = _csv("TOP30_DAT", p)
    rows = []
    for s, h, g in _po_srezam(t, ("full", "T2019")):
        for r in g.head(5).itertuples():
            rows.append([IM[s], h, r.data_prognoza, r.data_celi, _f(r.dolya_pct, 1), int(r.n_r_gt3)])
    return _tabl(["срез", "h", "прогноз", "цель", "%М17", "r>3"], rows)


BLOKI = {f[2:]: v for f, v in globals().items() if f.startswith("b_") and callable(v)}


def blok(imya: str, papka: Path = DIR) -> str:
    return f"<!-- T:{imya} -->\n```\n{BLOKI[imya](papka)}\n```\n<!-- /T -->"


def proverit(path: Path = OTCHET, papka: Path = DIR) -> list:
    """Список ошибок: блок в отчёте не совпал с csv, неизвестный блок, отчёта нет, строка шире 60 знаков."""
    if not path.exists():
        return [f"ошибка: нет отчёта {path.name}"]
    tekst, err = path.read_text(encoding="utf-8"), []
    for im, telo in _RE.findall(tekst):
        if im not in BLOKI:
            err.append(f"ошибка: неизвестный блок {im}")
        elif telo != BLOKI[im](papka):
            err.append(f"ошибка: блок {im} в отчёте не совпал с таблицами")
    est = {im for im, _ in _RE.findall(tekst)}
    err += [f"ошибка: в отчёте нет блока {im}" for im in BLOKI if im not in est]
    for i, s in enumerate(tekst.splitlines(), 1):
        if s.startswith("|") and len(s) > SHIRINA:
            err.append(f"ошибка: строка {i} таблицы шире {SHIRINA} знаков")
    return err
