"""Л17 (Т-003, круг 7): № 79 KOMB-3 — среднее позиций трёх готовых вариантов (OB-040, OBW-040, OBM-080) из их daily_positions.parquet.
Новых отборов здесь нет: позиции читаются из выходов вариантов (sha сверяются с манифестами), усредняются поровну и записываются как вариант № 79.
Данные позже 27.02.2026 не читаются (обрезка при чтении — `chest_k4.read_rows`). Текст CHEST_KRUG7.md — chest_krug.py."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chest_k4 as K4  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402

NAME = "KOMB-3"
KEYS = K4.KEYS
COLS = ["date", "strategy", "tf", "ticker", "approach", "test_year", "position", "daily_gross_return"]


def assemble_mean(frames):
    """Позиция = среднее позиций всех frames по (дата, стратегия, бумага); дневная доходность до комиссии линейна по позиции, поэтому усредняется так же.
    Наборы ключей и годы отбора всех frames должны совпадать (иначе ошибка, а не молчаливое объединение). Что источники — три разных варианта, а не один трижды,
    обеспечивают `parts_frames` (читает по именам `CL.KOMB_PARTS`) и `check` (sha источников различны)."""
    if len(frames) < 2:
        raise ValueError("для среднего нужно не менее двух вариантов")
    keyed = [f.sort_values(KEYS).set_index(KEYS) for f in frames]
    base = keyed[0]
    for k in keyed[1:]:
        if not (k.index.equals(base.index) and (k["test_year"].to_numpy() == base["test_year"].to_numpy()).all()):
            raise ValueError("наборы строк (ключи, годы отбора) усредняемых вариантов не совпали")
    out = base[["tf", "approach", "test_year"]].copy()
    out["position"] = sum(k["position"].to_numpy() for k in keyed) / len(keyed)
    out["daily_gross_return"] = sum(k["daily_gross_return"].to_numpy() for k in keyed) / len(keyed)
    return out.reset_index()[COLS].sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)


def parts_frames():
    """Строки daily_positions трёх вариантов `CL.KOMB_PARTS` (sha выходов сверены с манифестами)."""
    for n in CL.KOMB_PARTS:
        K4.verify_sha(CL.OUT / n)
    return [K4.read_rows(CL.OUT / n / CR.OUTS[0]) for n in CL.KOMB_PARTS]


def run_mean3(cfg):
    """Собирает KOMB-3 из трёх готовых вариантов; пишет выходы с манифестом (derived_from — sha трёх источников); возвращает секунды (для реестра)."""
    t0 = time.time()
    pos = assemble_mean(parts_frames())
    params = pd.DataFrame([{"component": n, "weight": 1 / len(CL.KOMB_PARTS)} for n in CL.KOMB_PARTS])
    wall = round(time.time() - t0, 1)
    K4.write_derived(cfg, pos, params, K4.sources_sha(CL.KOMB_PARTS, CL.OUT), wall)
    return wall


def check(bad):
    """Для --check: KOMB-3 (если уже в реестре) равен пересборке из трёх вариантов, три источника различны, sha источников равны записанным в манифесте."""
    if NAME not in set(CL.read_reestr()["name"]):
        return
    try:
        got = assemble_mean(parts_frames())
    except (SystemExit, FileNotFoundError, ValueError) as e:
        bad.append(f"krug7: {e}")
        return
    if not got.equals(pd.read_parquet(CL.OUT / NAME / CR.OUTS[0])):
        bad.append("krug7: KOMB-3 != пересборка из OB-040, OBW-040, OBM-080")
    import json
    src = json.loads((CL.OUT / NAME / "manifest.json").read_text())["derived_from"]
    if src != K4.sources_sha(CL.KOMB_PARTS, CL.OUT) or len(set(src.values())) != len(CL.KOMB_PARTS):
        bad.append("krug7: sha источников KOMB-3 не совпали с манифестом или источники совпадают друг с другом")


if __name__ == "__main__":
    mk = lambda v: pd.DataFrame({"date": pd.to_datetime(["2022-01-03", "2022-01-04"]), "strategy": "S3_Donchian", "ticker": "A", "tf": "daily", "approach": "A",  # noqa: E731
                                 "test_year": 2022, "position": [v, 0.0], "daily_gross_return": [v * 0.01, 0.0]})
    m = assemble_mean([mk(1.0), mk(0.0), mk(-1.0)])
    a1 = assemble_mean([mk(1.0), mk(1.0), mk(1.0)])
    assert list(m["position"]) == [0.0, 0.0] and list(a1["position"]) == [1.0, 0.0]
    print("OK")
