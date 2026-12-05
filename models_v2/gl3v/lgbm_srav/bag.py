"""Справочные строки H22-60.BAG и H22-60.BAGK1 против HAR-J K11.Jl15 (лист В21-ITOG). Обучений нет; итоговые версии не меняются.

Ряды full читаются только те, что уже открыты воротами № 9 и № 10 (`data/regen/gl3v_lgbm/h22bag/vorota/`): sha256 из `VOROTA_REZULTAT.csv` — до чтения, предикат
date < 2026-03-02 — при чтении. Ряд HAR-J h22 — тот же файл и тот же sha (`HARJ_SRC.csv`), что у прочих строк. Расчёт — `calc.compare` (те же окна, тот же DM), строки в основную
таблицу `run.build` не входят: поправка Холма и прежние разделы `SRAV_HARJ.md` остаются как были.
"""
from __future__ import annotations

import csv
from pathlib import Path

from . import calc, readers, render, spec
from .spec import SravError

CANDS = ("H22-60.BAG", "H22-60.BAGK1")
SERIES_REL = "data/regen/gl3v_lgbm/h22bag/vorota/{}.full.h22.parquet"
VOROTA = "docs/plany/lgbm/vorota/{}/VOROTA_REZULTAT.csv"
K_IDS = ("H22-11.ENS.K", "H22-18.ENSK1.K")  # `.K`-версии рядом: их строки берутся из основного расчёта
OUT_CSV, OUT_SVERKA = spec.SRAV_DIR / "SRAV_BAG.csv", spec.SRAV_DIR / "SRAV_BAG_SVERKA.csv"


def vorota_row(cand: str, repo: Path = spec.REPO) -> dict:
    r = next(csv.DictReader(open(Path(repo) / VOROTA.format(cand), encoding="utf-8", newline="")))
    if r["candidate"] != cand:
        raise SravError(f"VOROTA_REZULTAT.csv: кандидат {r['candidate']} ≠ {cand}")
    return r


def build(repo: Path = spec.REPO, harj_root: Path = spec.HARJ_ROOT, harj_csv: Path = spec.HARJ_SRC) -> dict:
    """Строки окон и сверка для BAG и BAGK1 против HAR-J h22; известный М17 — из результата ворот (LightGBM) и README (HAR-J)."""
    src = spec.harj_src(harj_csv)
    harj, hsha = readers.load_harj(22, harj_root, src)
    rows, sverka, files = [], [], [("HARJ h22: " + src[22]["file"], hsha)]
    for cand in CANDS:
        v = vorota_row(cand, repo)
        row = {"id": cand, "h": 22, "kl": "KL0", "src": "session", "series_id": "sha256:" + v["series_sha256"], "path": SERIES_REL.format(cand)}
        frames, fl = readers.load_session(row, repo)
        files += [(f"{cand}: {p}", s) for p, s in fl]
        win, sv = calc.compare(frames, harj, 22)
        rows += [{"id": cand, "h": 22} | w for w in win]
        own_l, own_h, kn_h = calc.own_m17(frames), calc.own_m17([harj]), float(src[22]["m17_readme"])
        kn_l = float(v["m17_full"])
        ok = abs(own_l - kn_l) <= spec.TOL_KNOWN_LGBM and abs(own_h - kn_h) <= spec.TOL_KNOWN_HARJ
        sverka.append({"id": cand, "h": 22} | sv | {"m17_lgbm_own": own_l, "m17_lgbm_known": kn_l, "m17_harj_own": own_h, "m17_harj_known": kn_h, "ok": ok})
    return {"rows": rows, "sverka": sverka, "files": files, "src": src}


def refuse_if_bad(res: dict) -> None:
    bad = [s["id"] for s in res["sverka"] if not s["ok"]]
    if bad:
        raise SravError(f"М17 справочного ряда не равен известному: {bad}")


def md_section(res: dict, main_rows: list) -> str:
    """Раздел «Справочно: BAG и BAGK1 против HAR-J»: окна full и 2022–2025 (и подпериод 2017–2021), рядом — строки `.K` из основного расчёта."""
    ks = [r for r in main_rows if r["id"] in K_IDS]
    if {r["id"] for r in ks} != set(K_IDS):
        raise SravError(f"в основном расчёте нет строк {K_IDS}: {sorted({r['id'] for r in ks})}")
    ordered = []
    for cand, k in zip(CANDS, K_IDS):
        ordered += [r for r in res["rows"] if r["id"] == cand] + [r for r in ks if r["id"] == k]
    files = "\n".join(f"| {n} | `{s}` |" for n, s in res["files"])
    tabs = "\n\n".join(f"### {w}\n\n{render.window_table(ordered, w)}" for w in ("full", "2022–2025", "2017–2021"))
    return f"""## 7. Справочно: устойчивые версии h22 (`H22-60.BAG`, `H22-60.BAGK1`) против HAR-J K11.Jl15

Статус: разработка, вывод из рядов, открытых воротами № 9 и № 10 (не пройдены, итоговые версии не меняются); обучений нет, новых открытий нет; строки с датой ≥ 2026-03-02 не читались. `H22-60.BAG` и `H22-60.BAGK1` — среднее по 16 наборам без 2 % дат, а действующие `H22-11.ENS.K` и `H22-18.ENSK1.K` (строки рядом, из разделов 1–4) — одна реализация; схема «без 2 % дат» сама ухудшает модель, поэтому числа BAG консервативные (`itog/ITOG.md`, раздел 15). Версии между собой по full не отбираются. Определения, окна и DM — как в разделах выше (те же строки, тот же расчёт); p без поправки на число сравнений; строки в поправку Холма и в таблицы выше не входят. Таблицы — `SRAV_BAG.csv` (все окна), сверка — `SRAV_BAG_SVERKA.csv`.

{tabs}

Входы (sha256 проверены до чтения) и сверка ключей и факта:

| ряд | sha256 |
|---|---|
{files}

{render.sverka_table(res["sverka"])}
"""
