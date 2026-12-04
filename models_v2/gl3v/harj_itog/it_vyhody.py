"""HARJ-ITOG: сборка всех выходов. `build()` — единственный путь от рядов к файлам: `out()` пишет его результат (и ряды в `ryady/`, и результаты теста 2019 в реестр), `check()` сравнивает файлы с пересборкой и НИЧЕГО не пишет."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_k3 import k3_dvizhok as D

from . import it_data as Dt, it_export as X, it_metr as M, it_reg as R, it_spec as S, it_tabl as T1, it_tabl2 as T2, it_tekst as TX

STATUS = "# статус: разработка; итог выбранной спецификации K5.k1-N-W6 (dev — цель ≤ 31.12.2021; full — 2017–2025 по дате прогноза); выборка 2026 не открывалась; тест 2019 — отдельный прогон"


def load() -> dict:
    Z = {}
    for h in S.HORIZONS:
        for w in ("dev", "full"):
            Z[("sel", h, w)], Z[("f26", h, w)], Z[("ex", h, w)] = Dt.cell(S.SELECTED, h, w), Dt.cell(S.FORMULA26, h, w), Dt.exact(h, w)
    return Z


def csv(df: pd.DataFrame) -> str:
    return STATUS + "\n" + df.to_csv(index=False)


def build() -> dict:
    """{'files': {имя: текст}, 'Z': ряды, 'res': результаты теста 2019, 'frames': ряды отдельных прогонов, 'kontrol': контроль воспроизведения}."""
    Z = load()
    p_full, p_dev = D.load_panel("full"), D.load_panel("dev")
    kontrol = {"воспроизведение": [Dt.control(S.SELECTED, h, w, p_full if w == "full" else p_dev) for h in S.HORIZONS for w in ("dev", "full")]}
    t19, res, diff, frames = T2.t2019(p_full, Z)
    fl, us = T2.filtr(p_full, p_dev), T2.ustojch(Z)
    tabs = {"SVOD.csv": T1.svod(Z, res), "TIKERY.csv": T1.tikery(Z), "GODA.csv": T1.goda(Z), "GODA_FORMULA26.csv": T1.goda(Z, "f26"), "T2019.csv": t19, "T2019_OBUCHENIE.csv": diff, "T2019_OBUCH_SVOD.csv": T2.t2019_summary(diff),
            "FILTR_M17.csv": fl["m17"], "FILTR_ZAMENY.csv": fl["zameny"], "FILTR_GODA.csv": fl["goda"], "FILTR_TOP10_h22.csv": fl["top"], "USTOJCH_BOOT.csv": us["boot"], "USTOJCH_GOD.csv": us["year"], "USTOJCH_BUMAGA.csv": us["ticker"]}
    files = {n: csv(df) for n, df in tabs.items()}
    files["KONTROL.json"] = json.dumps(kontrol, ensure_ascii=False, indent=1, default=str)
    files["ITOG.md"] = TX.itog(tabs, kontrol)
    return {"files": files, "Z": Z, "res": res, "frames": frames, "kontrol": kontrol}


def _bad_control(b: dict) -> list:
    return [c for c in b["kontrol"]["воспроизведение"] if not c["ok"]]


def out() -> int:
    R.need_registered()
    b = build()
    if _bad_control(b):
        print("контроль воспроизведения не пройден", _bad_control(b))
        return 1
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for n, t in b["files"].items():
        (S.DOCS / n).write_text(t, encoding="utf-8")
    shas = X.write(b["Z"])
    (S.RYADY / "README.md").write_text(X.readme(b["Z"], shas), encoding="utf-8")
    S.OUT.mkdir(parents=True, exist_ok=True)
    for (name, h), fr in b["frames"].items():
        fr.to_parquet(S.OUT / f"{S.T2019_ID[S.SELECTED.id if name == 'sel' else S.FORMULA26.id]}_h{h}.parquet", index=False)
    have = {(r["id"], r["h"]) for r in reestr.read(R.registry()) if r["kind"] == "res"}
    for (name, h), v in b["res"].items():
        st = S.SELECTED if name == "sel" else S.FORMULA26
        if (S.T2019_ID[st.id], str(h)) not in have:
            R.record(st, h, v["val"])
    return 0


def check() -> int:
    """Только чтение: файлы = пересборка; ряды на диске = исходные (значения), sha в README = sha файлов; М17 из выгруженных файлов = доложенному."""
    b, bad = build(), []
    bad +=[f"контроль: {c}" for c in _bad_control(b)]
    for n, t in b["files"].items():
        if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != t:
            bad.append(f"файл {n} не равен пересборке")
    shas = {f.name: X.sha(f) for f in sorted(S.RYADY.glob("HARJ_*")) if f.suffix in (".parquet", ".csv")}
    if not (S.RYADY / "README.md").exists() or (S.RYADY / "README.md").read_text(encoding="utf-8") != X.readme(b["Z"], shas):
        bad.append("README.md не равен пересборке (или sha файлов изменился)")
    for h in S.HORIZONS:
        src = X.frame(b["Z"][("sel", h, "full")])
        for d in (pd.read_parquet(S.RYADY / X.name(h, "parquet")), X.read_csv(S.RYADY / X.name(h, "csv"))):
            pd.testing.assert_frame_equal(d[X.COLS].reset_index(drop=True), src[X.COLS], check_exact=False, rtol=1e-15, atol=0)
        if abs(X.m17_self(X.read_csv(S.RYADY / X.name(h, "csv"))) - M.m17_of(b["Z"][("sel", h, "full")])) > 1e-12:
            bad.append(f"М17 из csv h{h} расходится")
    print("\n".join(bad) or "check: ок")
    return 1 if bad else 0
