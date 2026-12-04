"""K6: куб «комбинация × бумага × год × исполнение × комиссия» одной командой.

python3 -m moex_volatility.kontr.chestnyj.kub --out moex_volatility/kontr/out/kub/<метка> [--processy 6]

Пишет в каталог (читать — `kub_chtenie.Kub`):
  poz_<S>_<T>.npy   int8 (K, n)                  — позиции всех комбинаций на всём ряду бумаги (S1: 69 984, S2: 23 328 строк)
  yach_<S>_<T>.npy  float64 (K, G, 3, 2, 9)      — ячейки: комбинация × год (2015..2025) × исполнение × комиссия × поле (ispolnenie.POLYA)
  ceny_<T>.npz      даты, open, close, lr, lo, lc
  MANIFEST.json, SVERKA.json
Данные только через `dannye.zagruzit_ceny()` (дата < 2026-03-02). Год 2015 — с бара WARMUP=200 (2015-03-27).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .. import dannye, pozicii_a, run_a
from . import dvizhok, tri_ispolneniya as isp

GODA = list(range(2015, 2026))
BLOK = 2048
_CENY = None
_OUT = None


def _koren():
    return Path(__file__).resolve().parents[3]


def yacheyki_bloka(p, a, dates_gran):
    """(Kb, G, 3, 2, NPOL) для блока позиций p (Kb, n) int8."""
    p = p.astype(np.float64)
    lr, lo, lc = a["lr"], a["lo"], a["lc"]
    out = np.zeros((p.shape[0], len(dates_gran), 3, 2, isp.NPOL))
    for e in range(3):
        q = isp.v_pozicii(p, e)
        for ic, c in enumerate(isp.KOMISSII):
            out[:, :, e, ic, :] = isp.yacheyki(isp.chistaya(p, e, lr, lo, lc, c), q, dates_gran)
    return out


def stroit_bumagu(ticker, ceny, papka):
    t0 = time.time()
    a = dvizhok.massivy(ticker, ceny)
    a["lo"], a["lc"] = isp.ceny_otkrytie(a["open"], a["close"])
    gran = dvizhok.granicy_godov(a["dates"], GODA)
    np.savez(papka / f"ceny_{ticker}.npz", dates=a["dates"].values.astype("datetime64[ns]").astype(np.int64),
             open=a["open"], close=a["close"], lr=a["lr"], lo=a["lo"], lc=a["lc"])
    razm = {}
    for sid in dvizhok.STRATEGII:
        poz = dvizhok.polnaya_setka(sid, a)
        yach = np.zeros((poz.shape[0], len(GODA), 3, 2, isp.NPOL))
        for k0 in range(0, poz.shape[0], BLOK):
            yach[k0:k0 + BLOK] = yacheyki_bloka(poz[k0:k0 + BLOK], a, gran)
        np.save(papka / f"poz_{sid}_{ticker}.npy", poz)
        np.save(papka / f"yach_{sid}_{ticker}.npy", yach)
        razm[sid] = poz.shape[0]
    return ticker, len(a["close"]), razm, time.time() - t0


def _rabotnik(ticker):
    return stroit_bumagu(ticker, _CENY, _OUT)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifest(papka, n_po_bumagam, t_sek):
    kod = {p.name: sha256(p) for p in sorted(pozicii_a.KOD.glob("*.py"))}
    git = lambda *a: subprocess.run(["git", *a], cwd=_koren(), capture_output=True, text=True).stdout.strip()
    return {
        "metka": papka.name, "kommit": git("rev-parse", "HEAD"), "kommit_gryazno": bool(git("status", "--porcelain", "--", "moex_volatility/kontr/chestnyj")),
        "sha256_cen": run_a.sha256(dannye.CENY), "granica_dat": "date < 2026-03-02",
        "sha256_kod_v4_c22a": kod,
        "setki": {s: dict(zip(("signal", "risk", "ispolnenie"), [len(x) for x in dvizhok.seti(s)])) for s in dvizhok.STRATEGII},
        "k_komb": {s: int(np.prod([len(x) for x in dvizhok.seti(s)])) for s in dvizhok.STRATEGII},
        "indeks_kombinacii": "k = (i_sig * n_rm + i_rm) * n_ep + i_ep; порядок — expand_grid (sorted ключи, product)",
        "goda": GODA, "ispolneniya": list(isp.ISPOLNENIYA), "komissii": list(isp.KOMISSII), "polya_yacheyki": list(isp.POLYA),
        "os_yacheyki": ["komb", "god", "ispolnenie", "komissiya", "pole"], "warmup": 200,
        "bumagi_n_strok": n_po_bumagam, "sekund": round(t_sek, 1),
        "sha256_faylov": {p.name: sha256(p) for p in sorted(papka.glob("*.np[yz]"))},
    }


def main(argv=None):
    global _CENY, _OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--processy", type=int, default=6)
    ap.add_argument("--zerno", type=int, default=20261204)
    ap.add_argument("--bez-sverki", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"каталог {out} не пуст")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if run_a.sha256(dannye.CENY) != dannye.CENY_SHA256:
        raise SystemExit("sha256 цен не совпал")
    ceny = dannye.zagruzit_ceny()
    pozicii_a.zagruzit_kod()
    _CENY, _OUT = ceny, out
    bumagi = pozicii_a.spisok_bumag()
    n_po = {}
    with mp.get_context("fork").Pool(min(a.processy, 8)) as pool:
        for i, (t, n, razm, dt) in enumerate(pool.imap_unordered(_rabotnik, bumagi), 1):
            n_po[t] = n
            print(f"  [{i}/{len(bumagi)}] {t}: {n} строк, комбинаций {razm}, {dt:.0f} с", flush=True)
    m = manifest(out, n_po, time.time() - t0)
    (out / "MANIFEST.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
    print(f"куб построен за {time.time() - t0:.0f} с: {out}")
    if a.bez_sverki:
        return 0
    from . import sverka_kuba
    ok, vsego, tekst = sverka_kuba.sverit(out, a.zerno)
    print(tekst)
    return 0 if ok == vsego else 1


if __name__ == "__main__":
    sys.exit(main())
