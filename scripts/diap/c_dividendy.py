"""Ц11б: дивиденды этапа «Ц» (контракт C_KONTRAKT_DOP3.md, раздел 1).

zagruzit(konec, put=None, sha=None) -> DataFrame ticker, last_cum, dps (строки `godna_korr = 1`, `last_cum_date` ≤ konec)
dobavit_stolbcy(x, tablica_tk) -> копия баров бумаги со столбцами `div` (float64) и `zapret_div` (bool)
python3 scripts/diap/c_dividendy.py --sverka [--check]: сверка на ценах разработки -> cel/dividendy_sverka.csv
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c_dannye import GRANICA_RAZRABOTKI, KONEC, Otkaz  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F_TABLICA = ROOT / "docs/plany/diap/dividendy_kontr.csv"
F_SVERKA = ROOT / "docs/plany/diap/cel/dividendy_sverka.csv"
SHA = "1a29289f386ceccfa6f7d0486782a705830fc3666de10b12ece239391a57b287"
NALOG_K = 0.87  # длинная получает дивиденд после налога 13 %; короткая платит полный
MAKS_DOLYA = 0.5  # dps / close предыдущего бара должно быть меньше


def _sha(put):
    return hashlib.sha256(Path(put).read_bytes()).hexdigest()


def zagruzit(konec, put=None, sha=None):
    """Таблица выплат: sha256 файла ≠ `sha` — `Otkaz`; строки позже `konec` отбрасываются сразу после разбора (граница нестрогая);
    `konec` позже 03.02.2026 — `Otkaz`. Столбец `dps_rub` не читается вовсе."""
    konec = pd.Timestamp(konec).normalize()
    if konec > KONEC:
        raise Otkaz("дивиденды: konec %s позже границы %s" % (konec.date(), KONEC.date()))
    put = F_TABLICA if put is None else Path(put)
    if _sha(put) != (SHA if sha is None else sha):
        raise Otkaz("дивиденды: sha256 файла %s не совпал с ожидаемым" % put.name)
    t = pd.read_csv(put, usecols=["ticker", "last_cum_date", "dps_v_cenah", "godna_korr"])
    t = t[t["godna_korr"] == 1]
    t = pd.DataFrame({"ticker": t["ticker"].astype(str), "last_cum": pd.to_datetime(t["last_cum_date"]),
                      "dps": t["dps_v_cenah"].astype("float64")})
    return t[t["last_cum"] <= konec].sort_values(["ticker", "last_cum"]).reset_index(drop=True)


def _bar_otsechki(den, last_cum):
    """(g, dz): g — первый бар с днём строго позже last_cum; dz — день запрета (последний день не позже last_cum) либо None."""
    g = int(np.searchsorted(den, np.datetime64(last_cum), side="right"))
    return g, (den[g - 1] if g > 0 else None)


def dobavit_stolbcy(x, tablica_tk):
    """Столбцы `div` и `zapret_div` для баров одной бумаги (`den`, `close` обязательны; бары упорядочены по времени).
    div[g] = Σ dps / close[g−1]; 0 < dps/close < 0,5, иначе `Otkaz`. g = 0 — выплата пропущена; g = n — запрет без зачисления."""
    x = x.copy()
    n = len(x)
    div, zap = np.zeros(n), np.zeros(n, bool)
    den, close = x["den"].to_numpy(), x["close"].to_numpy(np.float64)
    for last_cum, dps in zip(tablica_tk["last_cum"], tablica_tk["dps"]):
        g, dz = _bar_otsechki(den, last_cum)
        if g == 0:
            continue
        zap |= den == dz
        if g < n:
            d = dps / close[g - 1]
            if not (0.0 < d < MAKS_DOLYA):
                raise Otkaz("дивиденд %s: dps/close = %r вне (0; %s)" % (pd.Timestamp(last_cum).date(), d, MAKS_DOLYA))
            div[g] += d
    x["div"], x["zapret_div"] = div, zap
    return x


def _kratnosti(rynok, tablica):
    """Строки сверки по выплатам бумаг рынка; пустой день отсечки — `den_otsechki` = NaT."""
    kuski = []
    for tk, b in sorted(rynok["bary"].items()):
        den, op, cl = b["den"].to_numpy(), b["open"].to_numpy(np.float64), b["close"].to_numpy(np.float64)
        for last_cum, dps in zip(*[tablica[tablica["ticker"] == tk][c] for c in ("last_cum", "dps")]):
            g, dz = _bar_otsechki(den, last_cum)
            if g == 0 or g >= len(den):
                continue
            kuski.append({"v": 1, "ticker": tk, "last_cum_date": pd.Timestamp(last_cum).date(), "den_zapreta": pd.Timestamp(dz).date(),
                          "den_otsechki": pd.Timestamp(den[g]).date(), "dps_v_cenah": dps, "close_do": cl[g - 1],
                          "open_otsechki": op[g], "dolya": (cl[g - 1] - op[g]) / dps, "dps_k_cene": dps / cl[g - 1]})
    return pd.DataFrame(kuski)


def _dolya_so_sdvigom(rynok, tablica, sdvig):
    """Доля падения при дне отсечки, сдвинутом на `sdvig` дней бумаги: (close последнего бара предыдущего дня − open дня) / dps."""
    znach = []
    for tk, b in sorted(rynok["bary"].items()):
        den = b["den"].to_numpy()
        dni, nach = np.unique(den, return_index=True)
        kon = np.concatenate([nach[1:], [len(den)]]) - 1
        op, cl = b["open"].to_numpy(np.float64)[nach], b["close"].to_numpy(np.float64)[kon]
        for last_cum, dps in zip(*[tablica[tablica["ticker"] == tk][c] for c in ("last_cum", "dps")]):
            g, _ = _bar_otsechki(den, last_cum)
            if g == 0 or g >= len(den):
                continue
            k = int(np.searchsorted(dni, den[g])) + sdvig
            if 1 <= k < len(dni):
                znach.append((cl[k - 1] - op[k]) / dps)
    return np.array(znach)


def _v_diapazone(z):
    return float(np.mean((z >= 0.5) & (z <= 1.5))) if len(z) else float("nan")


def sverka(rynok, tablica):
    """(таблица сверки, словарь показателей, список нарушений критерия)."""
    t = _kratnosti(rynok, tablica)
    tk_rynka = tablica[tablica["ticker"].isin(rynok["bary"])]
    pok = {"vyplat": len(t), "zagruzheno": len(tk_rynka), "mediana": float(t["dolya"].median()),
           "dolya_v_diapazone": _v_diapazone(t["dolya"].to_numpy())}
    for s in (-2, -1, 1, 2):
        pok["sdvig_%+d" % s] = _v_diapazone(_dolya_so_sdvigom(rynok, tablica, s))
    nar = []
    if pok["vyplat"] != pok["zagruzheno"]:
        nar.append("выплат с днём отсечки %d, загружено %d" % (pok["vyplat"], pok["zagruzheno"]))
    if not 0.70 <= pok["mediana"] <= 0.95:
        nar.append("медиана доли %.3f вне [0,70; 0,95]" % pok["mediana"])
    if not pok["dolya_v_diapazone"] >= 0.80:
        nar.append("доля в [0,5; 1,5] %.3f < 0,80" % pok["dolya_v_diapazone"])
    nar += ["при %s доля %.3f > 0,10" % (k, v) for k, v in pok.items() if k.startswith("sdvig") and not v <= 0.10]
    return t, pok, nar


def main(argv):
    if "--sverka" not in argv:
        print(__doc__)
        return 2
    import c_dannye as D
    r = D.zagruzit("razrabotka", "H1")
    tablica = zagruzit(GRANICA_RAZRABOTKI)
    t, pok, nar = sverka(r, tablica)
    t.to_csv(F_SVERKA, index=False)
    print("сверка дивидендов (H1, разработка):", {k: round(v, 3) if isinstance(v, float) else v for k, v in pok.items()})
    for s in nar:
        print("НАРУШЕНИЕ:", s)
    return 1 if (nar and "--check" in argv) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
