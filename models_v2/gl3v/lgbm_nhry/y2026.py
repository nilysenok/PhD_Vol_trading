"""В34-RYADY2: строки 05.01–03.02.2026 итоговых версий в `ryady_2026/` пакета. Источник — ряды листа В33-P26 (`data/regen/gl3v_lgbm/nh/p26/`), моделей нет.

Ключи `Y2026_h{1,5,22,22k1}`; схема файлов — как у full (`LGBM_NH_Y2026_<h>`, `LGBM_NH_POTERI_Y2026_<h>`, у h5 — `LGBM_NH_ZERNA_Y2026_h5`); `god` = 2026, `v_m17` и `tp_le_2025` ложны
(чтение А — год даты ≤ 2025, Б — цель ≤ 31.12.2025). М17 2026 — по `god` = 2026 и rv > 0. Предел дат — отказ в коде (`spec.check_limit`), чтение — с предикатом даты.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhry import build, losses, spec, sverka

OUT26 = spec.OUT / "ryady_2026"
P26 = spec.NH / "p26"
Y0 = pd.Timestamp("2026-01-01")
# ключ -> (ключ ворот, файл P26, версия в P26, ключ full, М17 янв–фев 2026, строк, М17 2017 — 03.02.2026)
KEYS = {
    "Y2026_h1": ("h1", "P26_h1", "H1-N.OBA.P", "full_h1", 0.481468, 442, 0.361103),
    "Y2026_h5": ("h5", "P26_h5", "H5-NHS.DS", "full_h5", 0.503900, 374, 0.624366),
    "Y2026_h22": ("h22", "P26_h22", "H22-NHS.DS", "full_h22", 0.555776, 85, 0.848211),
    "Y2026_h22k1": ("h22k1", "P26_h22", "H22-NHS.DS+K1", "full_h22k1", 0.555776, 85, 0.822459),
}
TICKERS = 17


def check_part(key: str, ser: pd.DataFrame) -> None:
    """Год даты прогноза: у full — не позже 2025, у Y2026 — ровно 2026; даты и цели не позже 03.02.2026. Иначе отказ."""
    spec.check_limit(ser)
    y = pd.to_datetime(ser["date"]).dt.year
    if key.startswith("Y2026") and not (y == 2026).all():
        raise RuntimeError(f"{key}: есть строки не 2026 года")
    if key.startswith("full") and (y > spec.END_A).any():
        raise RuntimeError(f"{key}: есть строки 2026 года в файле 2017–2025")


def _read(name: str) -> pd.DataFrame:
    d = pd.read_parquet(P26 / f"{name}.series.parquet", filters=[("date", ">=", Y0), ("date", "<", spec.BOUND)])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d


def make(key: str) -> dict:
    """{'ser', 'pot', 'seeds'(или None)} для ключа Y2026; потеря h5 — среднее потерь зёрен (как у full)."""
    gk, name, ver_src, _, _, _, _ = KEYS[key]
    d = _read(name)
    d = d[d["versiya"] == ver_src]
    versiya = spec.GATES[gk][2]
    if gk == "h5":
        seeds = d.assign(seed=d["seed_i"].map(dict(enumerate(spec.SEEDS))))[["ticker", "date", "tp", "rv", "seed", "f"]]
        ser = losses.series(losses.geo_of_seeds(seeds, "f"), versiya)
        sl = losses.seed_loss(seeds, "f")
        loss = sl.reindex(pd.MultiIndex.from_frame(ser[["ticker", "date"]])).to_numpy()
        zs = seeds.assign(versiya=versiya).sort_values(["ticker", "date", "seed"]).reset_index(drop=True)
        out = {"ser": ser, "pot": losses.poteri(ser, loss), "seeds": zs}
    else:
        ser = losses.series(d[["date", "ticker", "rv", "f", "tp"]], versiya)
        out = {"ser": ser, "pot": losses.poteri(ser), "seeds": None}
    check_part(key, out["ser"])
    return out


def file_names(key: str) -> dict:
    n = {"ser": f"{spec.PREFIX}_{key}", "pot": f"{spec.PREFIX}_POTERI_{key}"}
    if KEYS[key][0] == "h5":
        n["seeds"] = f"{spec.PREFIX}_ZERNA_{key}"
    return n


def data_files() -> list:
    return sorted(f"ryady_2026/{n}.{e}" for k in KEYS for n in file_names(k).values() for e in ("parquet", "csv"))


def write_all(out: Path = OUT26) -> dict:
    """Пишет 18 новых файлов; существующий файл не перезаписывается (отказ)."""
    out.mkdir(parents=True, exist_ok=True)
    made = {k: make(k) for k in KEYS}
    for key, m in made.items():
        for part, name in file_names(key).items():
            for ext in ("parquet", "csv"):
                if (out / f"{name}.{ext}").exists():
                    raise FileExistsError(out / f"{name}.{ext}")
    for key, m in made.items():
        for part, name in file_names(key).items():
            m[part].to_parquet(out / f"{name}.parquet", index=False)
            m[part].to_csv(out / f"{name}.csv", index=False)
    return made


def load_made() -> dict:
    made = {}
    for key in KEYS:
        n = file_names(key)
        made[key] = {p: (pd.read_parquet(OUT26 / f"{f}.parquet") if p in n else None) for p, f in n.items()}
        made[key].setdefault("seeds", None)
    return made


def m17_2026(pot: pd.DataFrame) -> float:
    """М17 строк 2026 года: god = 2026 и rv > 0 (в `v_m17` они не входят: там чтение А, год ≤ 2025)."""
    q = pot.assign(v26=(pot["god"] == 2026) & (pot["rv"] > 0))
    return losses.m17(q, "A", "v26")


def m17_period(full_pot: pd.DataFrame, pot26: pd.DataFrame) -> float:
    """М17 2017 — 03.02.2026 по объединению файлов: строки full (v_m17) и строки 2026 (rv > 0), пул строк."""
    both = pd.concat([full_pot[full_pot["v_m17"]], pot26[(pot26["god"] == 2026) & (pot26["rv"] > 0)]], ignore_index=True).assign(v=True)
    return losses.m17(both, "A", "v")


def route2(m: dict) -> float:
    """Второй путь: не по столбцу `loss`, а по ряду (h1, h22) или по зёрнам (h5) заново; М17 строк 2026 года."""
    if m["seeds"] is None:
        d = m["ser"].assign(q=losses.qlike_col(m["ser"]["rv"], m["ser"]["f"]))
    else:
        s = m["seeds"].assign(q=losses.qlike_col(m["seeds"]["rv"], m["seeds"]["f"]))
        d = s[s["rv"] > 0].groupby(["ticker", "date"], as_index=False)["q"].mean()
    return float(d.dropna(subset=["q"]).groupby("ticker")["q"].mean().mean())


def numbers(made26: dict, full: dict) -> list:
    rows = []
    for key, m in made26.items():
        _, _, _, fk, rec, n_rec, per_rec = KEYS[key]
        p = m["pot"]
        a, per, a2 = m17_2026(p), m17_period(full[fk]["pot"], p), route2(m)
        n, t = int(((p["god"] == 2026) & (p["rv"] > 0)).sum()), int(p["ticker"].nunique())
        ok = round(a, 6) == rec and round(per, 6) == per_rec and abs(a - a2) < 1e-12 and len(p) == n_rec and n == n_rec and t == TICKERS
        ok = ok and not p["v_m17"].any() and not p["tp_le_2025"].any() and (p["god"] == 2026).all()
        rows.append({"key": key, "m17_2026": a, "rec": rec, "m17_route2": a2, "period": per, "period_rec": per_rec, "n": len(p), "n_rec": n_rec, "tickers": t, "ok": bool(ok)})
    return rows


def keys_harj26(made26: dict) -> list:
    """Ключи (ticker, date, tp) наших рядов 2026 против `Y2026` HAR-J K14 (`ITOG2/ryady_2026`, только чтение); `diff` — список расхождений."""
    out = []
    for key, m in made26.items():
        h = KEYS[key][0].replace("k1", "").lstrip("h")
        hj = spec.read(spec.HARJ.parent / "ryady_2026" / f"{spec.HJ}_Y2026_h{h}.parquet", columns=["ticker", "date", "tp"])
        j = m["ser"][["ticker", "date", "tp"]].merge(hj, on=["ticker", "date"], how="outer", suffixes=("", "_hj"), indicator=True)
        l, r, b = j[j["_merge"] == "left_only"], j[j["_merge"] == "right_only"], j[j["_merge"] == "both"]
        diff = pd.concat([l.assign(side="только наши"), r.assign(side="только HAR-J")])[["ticker", "date", "side"]].assign(key=key)
        out.append({"key": key, "n_lgbm": len(m["ser"]), "n_harj": len(hj), "only_lgbm": len(l), "only_harj": len(r), "tp_diff": int((b["tp"] != b["tp_hj"]).sum()), "diff": diff})
    return out


def sums_lines() -> list:
    return [f"{build.sha256(spec.OUT / n)}  {n}" for n in data_files()]


def append_sums() -> list:
    """Дописывает суммы новых файлов в конец SHA256SUMS.txt; прежние строки не меняются (отказ, если уже дописано или прежний хвост не на месте)."""
    p = spec.DOCS / "SHA256SUMS.txt"
    old = p.read_text(encoding="utf-8")
    if "ryady_2026/" in old:
        raise RuntimeError("суммы 2026 уже дописаны")
    new = sums_lines()
    p.write_text(old + "\n".join(new) + "\n", encoding="utf-8")
    return new


LABEL26 = {"Y2026_h1": "h1", "Y2026_h5": "h5", "Y2026_h22": "h22 б/с", "Y2026_h22k1": "h22 с/с"}


def two_periods(res: list, res26: list) -> list:
    """Таблица двух периодов (≤ 60 знаков): М17 2017–2025 (чтение А, файлы full), 2017 — 03.02.2026 (объединение файлов), янв–фев 2026."""
    from models_v2.gl3v.lgbm_nhry.texts import f6, table
    full = {r["key"]: r["m17_A"] for r in res}
    return table(["версия", "2017–2025", "2017–03.02.26", "янв–фев 26"],
                 [[LABEL26[r["key"]], f6(full[KEYS[r["key"]][3]]), f6(r["period"]), f6(r["m17_2026"])] for r in res26])


def readme_block(made26: dict, res26: list) -> list:
    from models_v2.gl3v.lgbm_nhry.texts import f6, table
    t = ["## Строки 2026 года (`ryady_2026/`)", "",
         "Прогнозы с датой 05.01–03.02.2026: год — 2026 по дате прогноза (`step` = `god` = 2026), дата цели не позже 03.02.2026 (конец основной панели). Ряды взяты из листа В33-P26",
         "(`data/regen/gl3v_lgbm/nh/p26/`) без пересчёта моделей; их часть 2017–2025 равна рядам full (max|Δf| = 0). По этим строкам ничего не отбиралось (Л-031, Л-040).",
         "Отложенная выборка (с 02.03.2026) не открывалась; ни одной строки с датой прогноза или цели позже 03.02.2026 (отказ в коде и тест).", "",
         f"Файлы: `{spec.PREFIX}_Y2026_<h>`, `{spec.PREFIX}_POTERI_Y2026_<h>` (схема как у full; `v_m17` и `tp_le_2025` ложны: чтение А — год даты ≤ 2025, Б — цель ≤ 31.12.2025),",
         f"`{spec.PREFIX}_ZERNA_Y2026_h5` (зёрна 42, 43, 44; `f` ряда — геометрическое среднее, `loss` — среднее потерь зёрен); `<h>` = `h1`, `h5`, `h22` (без дивидендного сигнала), `h22k1` (с ним).",
         "М17 2026 — по `god` = 2026 и rv > 0, среднее по 17 бумагам среднего QLIKE бумаги. Суммы — в конце `SHA256SUMS.txt` (прежние 40 строк не менялись).", ""]
    t += table(["ключ", "строк", "дат", "бумаг", "rv ≤ 0"], [[k, str(len(m["ser"])), str(m["ser"]["date"].nunique()), str(m["ser"]["ticker"].nunique()), str(int((m["ser"]["rv"] <= 0).sum()))] for k, m in made26.items()])
    t += ["", "У h22 это 5 дат прогноза (последняя 12.01.2026): цель на 22 дня вперёд должна быть не позже 03.02.2026. Без сигнала и с ним прогнозы h22 на этих 85 строках совпадают",
          "побитно, поэтому М17 равны.", "", "Сверка: М17 строк 2026 из файлов равна `p26/DVA_PERIODA.md` до шести знаков, второй путь (по ряду или зёрнам, не по `loss`) совпал до 1e-12:", ""]
    t += table(["ключ", "янв–фев 26", "записано", "2017–03.02.26"], [[r["key"], f6(r["m17_2026"]), f6(r["rec"]), f6(r["period"])] for r in res26])
    t += ["", "Ключи (ticker, date, tp) совпали с рядами `Y2026` HAR-J K14 полностью (расхождений нет): `python3 -m models_v2.gl3v.lgbm_nhry --check`.", ""]
    return t


def main() -> int:
    made = write_all()
    new = append_sums()
    print(f"новых файлов данных: {len(new)}; строк: " + ", ".join(f"{k} {len(m['ser'])}" for k, m in made.items()))
    return check()


def write_docs() -> None:
    """README и записка из готовых файлов (данные не пишутся и не пересчитываются); суммы читаются из `SHA256SUMS.txt`."""
    from models_v2.gl3v.lgbm_nhry import texts
    made = sverka.load_made()
    lines = (spec.DOCS / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    texts.write(made, sverka.numbers(made), sverka.keys_harj(made), lines)


def check() -> int:
    made, full = load_made(), sverka.load_made()
    for k, m in made.items():
        check_part(k, m["ser"])
    res = numbers(made, full)
    for r in res:
        print(f"{'ок ' if r['ok'] else 'НЕТ'} {r['key']:12s} М17 2026 {r['m17_2026']:.6f} (записано {r['rec']:.6f}; второй путь {r['m17_route2']:.6f}); 2017 — 03.02.26 {r['period']:.6f} (записано {r['period_rec']:.6f}); строк {r['n']}, бумаг {r['tickers']}")
    for k in keys_harj26(made):
        print(f"ключи {k['key']:12s} у нас {k['n_lgbm']} у HAR-J {k['n_harj']} только у нас {k['only_lgbm']} только у HAR-J {k['only_harj']} разный tp {k['tp_diff']}")
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    if "--docs" in sys.argv:
        write_docs()
        raise SystemExit(0)
    raise SystemExit(main() if "--build" in sys.argv else check())
