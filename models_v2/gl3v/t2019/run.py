"""Тест 2019: регистрация → расчёт → таблица. Порядок: `--register` (до счёта), `--rerun`, `--write`, `--check` (ничего не пишет)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from ..common import reestr
from . import bound, calc, hyb, render, spec

NOTE = "тест 2019: срез шага Y=2019 ряда версии FIX; параметры из манифеста, подбора нет"
NOTE_HYB = "тест 2019: гибрид h1 = D1 над B0 = L, шаг Y=2019 (обучение t+ <= 2018-12-31); D1 выбрана на dev, включающем 2019 (58); подбора нет"


def registered(path: Path) -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}


def register(path: Path = reestr.REESTR, fix_dir: Path = spec.FIX_DIR) -> int:
    """Регистрация пар (id, h) до счёта; уже зарегистрированные пропускаются. Возвращает число новых."""
    if not spec.SPEC_MD.exists():
        raise SystemExit("нет T2019_SPEC.md: спецификация пишется до регистрации")
    if not spec.HYB_SPEC_MD.exists():
        raise SystemExit("нет T2019_HYB_SPEC.md: спецификация гибрида пишется до регистрации")
    have, n = registered(path), 0
    for u in spec.all_units(fix_dir):
        if u["src"] == "res" or (u["id"], str(u["h"])) in have:
            continue  # резерв — копия ряда, счёта нет: в реестр (единица N — испытание) не пишется
        hyb = u["src"] == "hyb"
        code, par = (spec.hyb_code_sha(), spec.hyb_params_sha(fix_dir)) if hyb else (spec.code_sha(), spec.params_sha(fix_dir))
        reestr.register(u["id"], spec.TEAM, spec.CYCLE, "dev", code, par, NOTE_HYB if hyb else NOTE, path=path, h=u["h"])
        have.add((u["id"], str(u["h"])))
        n += 1
    return n


def require_registered(units: list, path: Path) -> None:
    have = registered(path)
    miss = sorted({(u["id"], u["h"]) for u in units if u["src"] != "res" and (u["id"], str(u["h"])) not in have})
    if miss:
        raise SystemExit(f"не зарегистрировано до счёта: {miss[:3]}… ({len(miss)}); сначала --register")


def compute(path: Path = reestr.REESTR, fix_dir: Path = spec.FIX_DIR, units: list | None = None) -> tuple:
    """(строки CSV, кадры по единицам). Отказывает до расчёта, если пара не зарегистрирована. `units` — из снимка; по умолчанию текущие версии FIX."""
    units = spec.all_units(fix_dir) if units is None else units
    require_registered(units, path)
    rows, frames = [], {}
    for kind in (("fix", "m7"), ("hyb",), ("res",)):  # гибрид — после каналов, резерв — после моделей-источников
        for u in (u for u in units if u["src"] in kind):
            if kind == ("hyb",):
                r, fr = hyb.hyb_row(u, units, frames)
            elif kind == ("res",):
                r, fr = hyb.res_row(u, {(x["id"], x["h"]): x for x in rows}, frames, fix_dir)
            else:
                r, fr = calc.unit_row(u)
            rows.append(r)
            frames[(u["id"], u["h"])] = fr
    hist = calc.dissertation()
    printed = {(m, h): calc.printed_row(m, h) for m in ("HAR-J", "XGBoost", "LightGBM", "LSTM", "GRU", "GJR-GARCH") for h in spec.HS}
    return render.build_rows(rows, printed, hist), frames


def read_rerun(doc: Path) -> list | None:
    p = Path(doc) / "T2019_RERUN.csv"
    if not p.exists():
        return None
    return [{"h": int(r["h"]), "n": int(r["n"]), "max_abs_diff": float(r["max_abs_diff"]), "bitwise": r["bitwise"] == "True"}
            for r in csv.DictReader(open(p, encoding="utf-8"))]


def rerun(doc: Path = spec.DOC) -> list:
    out = [bound.rerun_harj(h) for h in spec.HS]
    lines = ["h,n,max_abs_diff,bitwise"] + [f"{x['h']},{x['n']},{x['max_abs_diff']!r},{x['bitwise']}" for x in out]
    (Path(doc) / "T2019_RERUN.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def series_2019(frames: list) -> pd.DataFrame:
    base = None
    for i, f in enumerate(frames):
        d = f[pd.to_datetime(f["date"]).dt.year == spec.YEAR].sort_values(["date", "ticker"]).reset_index(drop=True)
        base = d[["date", "ticker", "rv"]].copy() if base is None else base
        if not (d[["date", "ticker"]].equals(base[["date", "ticker"]])):
            raise ValueError("ключи зёрен 2019 не совпали")
        base[f"f_s{i}"] = d["f"].to_numpy()
    return base


def outputs(path: Path, fix_dir: Path, doc: Path, units: list | None = None) -> tuple:
    rows, frames = compute(path, fix_dir, units)
    return render.to_csv(rows), render.to_md(rows, bound.boundary_table(), read_rerun(doc)), frames


def write(doc: Path = spec.DOC, data_dir: Path = spec.OUT_DATA, path: Path = reestr.REESTR, fix_dir: Path = spec.FIX_DIR) -> None:
    """Единицы — из живого FIX (+ справочные прежние); все пары должны быть зарегистрированы. Вместе с таблицей пишется снимок единиц и sha манифестов."""
    units = spec.units_all(fix_dir)
    csv_text, md_text, frames = outputs(path, fix_dir, doc, units)  # всё посчитано до первой записи
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    for (id_, h), fr in frames.items():
        series_2019(fr).to_parquet(Path(data_dir) / f"{id_}_h{h}.parquet", index=False)
    (Path(doc) / "T2019.csv").write_text(csv_text, encoding="utf-8")
    (Path(doc) / "T2019.md").write_text(md_text, encoding="utf-8")
    spec.save_snapshot(doc, units, fix_dir)


TOL_CHECK = 0.0  # допуск сверки записанных файлов с пересборкой: текст таблицы (6 знаков CSV) и ряды parquet — побитно; число манифеста против пересчёта М17 — `calc.TOL_FIX` (1,5·10⁻⁴)


def _canon(units: list) -> str:
    return json.dumps(units, sort_keys=True, ensure_ascii=False)


def check(doc: Path = spec.DOC, data_dir: Path = spec.OUT_DATA, path: Path = reestr.REESTR, fix_dir: Path = spec.FIX_DIR) -> list:
    """Замечания (пусто — всё сходится). Ничего не пишет. R14: основание «ок» — пересборка из рядов по живым манифестам FIX (`fix_dir`): единицы берутся из манифестов,
    М17 теста 2019 и ряды считаются заново, записанные `T2019.csv`, `T2019.md`, ряды — сверка с допуском `TOL_CHECK`. Снимок `--write` — журнал входов: он сверяется с живыми манифестами (свежесть `spec.stale`, список единиц),
    но «ок» не даёт: согласованная подмена снимка и таблицы не проходит, потому что единицы и числа берутся не из снимка."""
    try:
        snap_units = spec.load_snapshot(doc)
    except ValueError as e:
        return [str(e)]
    if snap_units is None:
        return [f"{spec.SNAP_NAME}: нет снимка единиц (сначала --write)"]
    old = spec.stale(doc, fix_dir)  # R13: снимок не того выпуска FIX — красный, а не зелёный по устаревшему входу
    if old:
        return old
    units = spec.units_all(fix_dir)  # R14: единицы — из живых манифестов, не из снимка
    bad = [] if _canon(units) == _canon(snap_units) else [f"{spec.SNAP_NAME}: список единиц снимка не совпал с живыми манифестами (журнал входов расходится): сначала --write"]
    try:
        csv_text, md_text, frames = outputs(path, fix_dir, doc, units)
    except ValueError as e:  # число манифеста не сошлось с пересчётом М17 (`calc.check_manifest`)
        return bad + [str(e)]
    bad += [f"{n}: файл не совпал с пересборкой" for n, t in (("T2019.csv", csv_text), ("T2019.md", md_text))
           if not (Path(doc) / n).exists() or (Path(doc) / n).read_text(encoding="utf-8") != t]
    for (id_, h), fr in frames.items():
        p = Path(data_dir) / f"{id_}_h{h}.parquet"
        if not p.exists() or not pd.read_parquet(p).equals(series_2019(fr)):
            bad.append(f"{p.name}: ряд не совпал")
    rr = read_rerun(doc)
    if rr is None or not (len(rr) == len(spec.HS) and all(x["bitwise"] for x in rr)):
        bad.append("T2019_RERUN.csv: нет или повтор HAR-J FINAL не побитный")
    return bad
