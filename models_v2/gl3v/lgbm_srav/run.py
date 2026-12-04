"""Сборка таблицы сравнения: версии из VERSII_SRAV.csv, ряды HAR-J из HARJ_SRC.csv; пересчёт при смене любой строки."""
from __future__ import annotations

from pathlib import Path

from . import calc, readers, spec
from .spec import SravError


def build(repo: Path = spec.REPO, gl3v: Path = spec.GL3V_ROOT, harj_root: Path = spec.HARJ_ROOT,
          versii: Path = spec.VERSII, summary: Path = spec.SUMMARY, harj_csv: Path = spec.HARJ_SRC) -> dict:
    """Все таблицы: `rows` (версия × окно), `sverka` (по версии), `files` (путь, sha256)."""
    src = spec.harj_src(harj_csv)
    rows, sverka, files, harj_cache = [], [], [], {}
    for v in spec.versions(versii):
        h = v["h"]
        if h not in harj_cache:
            harj_cache[h] = readers.load_harj(h, harj_root, src)
            files.append((f"HARJ h{h}: {src[h]['file']}", harj_cache[h][1]))
        harj = harj_cache[h][0]
        frames, fl = readers.load_lgbm(v, repo, gl3v)
        files += [(f"{v['id']}: {p}", s) for p, s in fl]
        win, sv = calc.compare(frames, harj, h)
        rows += [{"id": v["id"], "h": h} | w for w in win]
        sverka.append({"id": v["id"], "h": h} | sv | known(v, frames, harj, src[h], summary))
    return {"rows": rows, "sverka": sverka, "files": files, "src": src}


def known(v: dict, frames: list, harj, src: dict, summary: Path) -> dict:
    """М17 каждого ряда на своём окне против известного (LightGBM — ITOG_SUMMARY.csv, HAR-J — README ветки)."""
    own_l, own_h = calc.own_m17(frames), calc.own_m17([harj])
    kn_l, kn_h = spec.known_lgbm(v["id"], summary), float(src["m17_readme"])
    ok = abs(own_l - kn_l) <= spec.TOL_KNOWN_LGBM and abs(own_h - kn_h) <= spec.TOL_KNOWN_HARJ
    return {"m17_lgbm_own": own_l, "m17_lgbm_known": kn_l, "m17_harj_own": own_h, "m17_harj_known": kn_h, "ok": ok}


def refuse_if_bad(res: dict) -> None:
    bad = [s["id"] for s in res["sverka"] if not s["ok"]]
    if bad:
        raise SravError(f"М17 ряда не равен известному: {bad}")
