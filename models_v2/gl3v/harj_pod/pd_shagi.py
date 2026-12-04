"""HARJ-POD: шаги порядка круга — карточка (sha) → регистрация → контроль воспроизведения → dev (`DEV.csv` + sha256) → full и тест 2019 (только после `DEV.csv`). Каждый шаг сам проверяет предшествующий:
расчёт до регистрации и full до `DEV.csv` — отказ (SystemExit). Панели грузит `LOAD` (тесты подменяют). Ряды новых клеток — `data/regen/gl3v/HARJ/POD/K<N>/`; ряды клеток с `istochnik` берутся готовыми."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_kontrol as KC

from . import pd_dvizhok as E, pd_metr as M, pd_reg as R, pd_spec as S

LOAD = D.load_panel
ITOG_T2019 = S.ROOT / "data/regen/gl3v/HARJ/ITOG/K5.k1-N-W6.T2019_h{h}.parquet"
FIXED = (("K3.S1", dict(forma="0", skachki="5", okna="per", okno_let="ras", pereocenka="12", istochnik="K3")),
         ("K5.k1-N-W6", dict(forma="0.5", skachki="1", okna="nep", okno_let="6", pereocenka="12", istochnik="K5")),
         ("K5.k5-W6", dict(forma="0.5", skachki="5", okna="per", okno_let="6", pereocenka="12", istochnik="K5")))  # контрольный гейт: ряды прежних кругов воспроизводятся до 1e-9
_MEMO: dict = {}
DEV_CSV, DEV_SHA, FULL_CSV, TEST_CSV, KONTROL = "DEV.csv", "DEV.sha256", "FULL.csv", "T2019.csv", "KONTROL.json"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def karta(n: int, write: bool = True) -> tuple:
    """Карточка круга существует и её sha записана (`KARTA.json`); изменена после записи — отказ."""
    cells, sha, f = S.read_cells(n), S.card_sha(n), S.docs(n) / "KARTA.json"
    if f.exists():
        if json.loads(f.read_text(encoding="utf-8"))["sha"] != sha:
            S.die("карточка изменена после записи sha")
    elif write:
        f.write_text(json.dumps({"sha": sha, "time": now(), "клеток": len(cells)}, ensure_ascii=False), encoding="utf-8")
    else:
        S.die("sha карточки не записана (KARTA.json нет)")
    return cells


def panel(scope: str):
    return _MEMO.setdefault(("panel", scope), LOAD(scope))


def engine(c: S.Cell, h: int, scope: str) -> dict:
    """Ряд клетки движком (в памяти, без записи): допуск — n ≥ 250 у каждой бумаги на каждом якоре, ранг, закрытость обучения, прогнозы конечны и > 0."""
    k = (c.id, c.fields, h, scope)
    if k not in _MEMO:
        try:
            fr, info = E.forecast(panel(scope), c, h, scope)
            ok = bool(np.isfinite(fr["f"].to_numpy()).all() and (fr["f"].to_numpy() > 0).all())
            _MEMO[k] = {"adm": ok, "error": "" if ok else "прогноз не конечен или ≤ 0", "fr": fr, "info": info}
        except (D.Inadmissible, D.PitError) as e:
            _MEMO[k] = {"adm": False, "error": str(e)}
    return _MEMO[k]


def controls(cells) -> list:
    out = {i: S.parse_cell(dict(id=i, **kw)) for i, kw in FIXED}
    out.update({c.id: c for c in cells if c.istochnik})
    return list(out.values())


def control(n: int, cells) -> dict:
    """Пересчёт движком рядов прежних кругов (контрольные клетки и все клетки с готовыми рядами) на dev и full и тест 2019 K5.k1-N-W6 против ITOG: до 1e-9."""
    res = {}
    for c in controls(cells):
        for h in S.HORIZONS:
            for scope in ("dev", "full"):
                r = engine(c, h, scope)
                res[f"{c.id}.h{h}.{scope}"] = KC.compare(r["fr"], pd.read_parquet(S.series_path(c, h, scope, n))) if "fr" in r else {"ok": False, "error": r["error"]}
            ref = Path(str(ITOG_T2019).format(h=h))
            if c.id == "K5.k1-N-W6" and ref.exists():  # отдельный прогон теста 2019 пакета ITOG
                fr = test_frame(c, h)[0]
                res[f"{c.id}.h{h}.test2019"] = KC.compare(fr, pd.read_parquet(ref)) if fr is not None else {"ok": False}
    return res


def control_ok(res: dict) -> bool:
    return bool(res) and all(v["ok"] for v in res.values())


def test_frame(c: S.Cell, h: int) -> tuple:
    k = (c.id, c.fields, h, "test")
    if k not in _MEMO:
        try:
            _MEMO[k] = E.run_test(panel("full"), c, h)
        except D.Inadmissible as e:
            _MEMO[k] = (None, {"error": str(e)})
    return _MEMO[k]


def need_control(n: int) -> None:
    f = S.docs(n) / KONTROL
    if not f.exists() or not control_ok(json.loads(f.read_text(encoding="utf-8"))):
        S.die("контроль воспроизведения не пройден или не записан: счёт остановлен")


def official(c: S.Cell, h: int, scope: str, n: int, r: dict) -> pd.DataFrame:
    """Официальный ряд: готовый (istochnik) или посчитанный движком."""
    return pd.read_parquet(S.series_path(c, h, scope, n)) if c.istochnik else r["fr"]


def _write_series(c, h, scope, n, r) -> None:
    S.out(n).mkdir(parents=True, exist_ok=True)
    r["fr"].to_parquet(S.series_path(c, h, scope, n), index=False)
    S.series_path(c, h, scope, n).with_suffix(".info.json").write_text(json.dumps(r["info"], ensure_ascii=False), encoding="utf-8")


def csv_text(rows: list, status: str) -> str:
    return status + "\n" + pd.DataFrame(rows).to_csv(index=False)


def dev_rows(n: int, cells) -> tuple:
    res = {(c.id, h): engine(c, h, "dev") for c in cells for h in S.HORIZONS}
    rows = []
    for c in cells:
        for h in S.HORIZONS:
            r = res[(c.id, h)]
            row = {"id": c.id, "h": h, "adm": r["adm"], "error": r["error"], "time": now(), "источник": c.istochnik or "круг"}
            if "fr" in r:
                nn = [m["n"] for a in r["info"].values() for t, m in a.items() if t != "_pit"]
                ex = E.excluded_counts(panel("dev"), c, h)
                fr = official(c, h, "dev", n, r)
                row.update({"m17_dev": M.m17_window(fr, "dev"), "n_rows": len(fr), "n_min": min(nn), "excl_pairs": ex["pairs"], "excl_in_eval": ex["in_eval"], "repl": int(fr["repl"].sum())})
            rows.append(row)
    return res, rows


def cmd_dev(n: int, cells) -> list:
    R.need_registered(n, cells)
    need_control(n)
    if (S.docs(n) / DEV_CSV).exists():
        S.die("dev уже считался (DEV.csv есть)")
    res, rows = dev_rows(n, cells)  # весь счёт dev — до первой записи
    for c in (c for c in cells if not c.istochnik):
        for h in S.HORIZONS:
            if "fr" in res[(c.id, h)]:
                _write_series(c, h, "dev", n, res[(c.id, h)])
                R.record(c.id, h, next(r for r in rows if r["id"] == c.id and r["h"] == h)["m17_dev"])
    text = csv_text(rows, f"# статус: разработка; круг {n} (подводка), dev (дата цели ≤ 31.12.2021); full и тест 2019 не считались")
    (S.docs(n) / DEV_CSV).write_text(text, encoding="utf-8")
    (S.docs(n) / DEV_SHA).write_text(sha_text(text) + "\n", encoding="utf-8")
    return [f"{r['id']} h{r['h']}: dev {r.get('m17_dev', float('nan')):.6f} допущена {r['adm']} {r['error']}" for r in rows]


def dev_gate(n: int) -> pd.DataFrame:
    """Условие full и теста 2019: DEV.csv записан, его sha256 совпадает с записанным, контроль ok; иначе отказ."""
    d, s = S.docs(n) / DEV_CSV, S.docs(n) / DEV_SHA
    if not d.exists() or not s.exists():
        S.die("full до записи таблицы dev (DEV.csv / DEV.sha256 нет)")
    if sha_text(d.read_text(encoding="utf-8")) != s.read_text().strip():
        S.die("DEV.csv изменён после записи sha256")
    need_control(n)
    return pd.read_csv(d, comment="#")


def full_rows(n: int, cells, dev: pd.DataFrame) -> tuple:
    rows, res = [], {}
    for c in cells:
        for h in S.HORIZONS:
            d = dev[(dev["id"] == c.id) & (dev["h"] == h)].iloc[0]
            row = {"id": c.id, "h": h, "adm": bool(d["adm"]), "error": "", "time": now(), "источник": c.istochnik or "новый просмотр", "новый_просмотр": not c.istochnik}
            if row["adm"]:
                r = res[(c.id, h)] = engine(c, h, "full")
                fr = official(c, h, "full", n, r)
                row.update({"m17_full": M.m17_window(fr, "full"), "n_rows": len(fr), "repl": int(fr["repl"].sum()), "m17_full_bez_zamen": M.m17_window(r["fr"], "full", nof=True), "D1_девяти_годовых": M.d1_full(fr)})
            else:
                row["error"] = "не допущена на dev: " + str(d["error"])
            rows.append(row)
    return res, rows


def cmd_full(n: int, cells) -> list:
    R.need_registered(n, cells)
    dev = dev_gate(n)
    if (S.docs(n) / FULL_CSV).exists():
        S.die("full уже считался (FULL.csv есть)")
    res, rows = full_rows(n, cells, dev)
    for c in (c for c in cells if not c.istochnik):
        for h in S.HORIZONS:
            if (c.id, h) in res:
                _write_series(c, h, "full", n, res[(c.id, h)])
    (S.docs(n) / FULL_CSV).write_text(csv_text(rows, "# статус: full (2017–2025 по дате прогноза); новый просмотр — клетка без готового ряда"), encoding="utf-8")
    return [f"{r['id']} h{r['h']}: full {r.get('m17_full', float('nan')):.6f} допущена {r['adm']}" for r in rows]


def test_rows(n: int, cells, dev: pd.DataFrame) -> tuple:
    rows, frames = [], {}
    for c in cells:
        for h in S.HORIZONS:
            fr, info = test_frame(c, h)
            row = {"id": c.id, "h": h, "adm": fr is not None, "error": "" if fr is not None else info["error"], "time": now()}
            if fr is not None:
                frames[(c.id, h)] = (fr, info)
                row.update({"m17_test2019": M.m17_years(fr, [S.TEST_YEAR]), "m17_val2018": M.m17_years(fr, [S.VAL_YEAR]), "repl": M.repl_year(fr, S.TEST_YEAR), "m17_test2019_bez_zamen": M.m17_years(fr, [S.TEST_YEAR], nof=True),
                            "n_min": int(fr["n_train"].min()), "obuchenie_do": info["_train"]["max_date"], "cel_do": info["_train"]["max_tp"]})
            rows.append(row)
    return frames, rows


def cmd_test(n: int, cells) -> list:
    R.need_registered(n, cells)
    dev = dev_gate(n)
    if (S.docs(n) / TEST_CSV).exists():
        S.die("тест 2019 уже считался (T2019.csv есть)")
    frames, rows = test_rows(n, cells, dev)
    S.out(n).mkdir(parents=True, exist_ok=True)
    byc = {c.id: c for c in cells}
    for (cid, h), (fr, info) in frames.items():
        fr.to_parquet(S.test_path(byc[cid], h, n), index=False)
        R.record(byc[cid].t2019_id, h, next(r for r in rows if r["id"] == cid and r["h"] == h)["m17_val2018"])
    (S.docs(n) / TEST_CSV).write_text(csv_text(rows, "# статус: тест 2019 отдельным прогоном (обучение 2014–2017, цель ≤ 31.12.2017; 2018 — валидация, одна оценка на 2019)"), encoding="utf-8")
    return [f"{r['id']} h{r['h']}: тест 2019 {r.get('m17_test2019', float('nan')):.6f}; валидация 2018 {r.get('m17_val2018', float('nan')):.6f}" for r in rows]
