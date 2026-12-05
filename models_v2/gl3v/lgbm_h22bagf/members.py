"""Члены F3 и MON ансамбля на строках кадра окна: усреднение по B = 16 моделям и по трём зёрнам — `lgbm_h22bag.score.member_series` (импорт без правки); здесь — строки теста шагов окна,
сборка шагов (2017–2020 из готовых рядов dev; 2021–2025 full — из рядов обучений ворот), проверки PIT и прореживания, сверка шага 2021 и файл членов full.
Ряды одиночных реализаций b на full не строятся: в кэш кладутся только f отдельных моделей, а читается лишь среднее по всем b (одиночные на full не открываются).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DF, score as SC, store
from models_v2.gl3v.lgbm_h22bagf import window as W
from models_v2.gl3v.lgbm_irao import probe as P


class KeysF:
    """Строки теста всех шагов окна подряд (по порядку лет) и позиции строк кадра D в них. dev (`exact`): наборы строк равны целиком, как у `score.Keys`; full: каждая строка кадра найдена, факт RV совпал."""

    def __init__(self, pr: pd.DataFrame, D: pd.DataFrame, years, exact: bool):
        self.pr, self.years = pr, tuple(years)
        self.test = {Y: P.split(pr, Y)[2] for Y in self.years}
        fr = pd.concat([pr.loc[t, ["date", "ticker"]].assign(rv=pr.loc[t, "y"].to_numpy()) for t in self.test.values()], ignore_index=True)
        pos = pd.MultiIndex.from_frame(fr[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(D[["date", "ticker"]]))
        if (pos < 0).any() or not np.allclose(fr["rv"].to_numpy()[pos], D["rv"].to_numpy(), rtol=1e-12) or (exact and len(fr) != len(D)):
            raise SystemExit("отказ: строки теста шагов не совпали с кадром окна (ключи или факт RV)")
        self.pos, self.n_extra = pos, len(fr) - len(D)


def check_thinning(pr: pd.DataFrame, Y: int, seed: int, b: int) -> None:
    """Прореживание — блоки по датам: выброшены ВСЕ обучающие строки ровно k = round(0,02 · число дат) дат, выбранных из дат обучающей части шага (не отдельные строки)."""
    fit, _, _ = P.split(pr, Y)
    dates = pr["date"].to_numpy("datetime64[ns]")
    drop = DF.drop_rows(dates, fit, b, seed)
    gone, k = np.unique(dates[drop]), int(np.floor(DF.FRAC * len(np.unique(dates[fit])) + 0.5))
    if len(gone) != k or int(np.isin(dates[fit], gone).sum()) != len(drop) or not set(drop.tolist()) <= set(fit.tolist()):
        raise SystemExit(f"отказ: прореживание шага {Y} (зерно {seed}, b {b}) не блоками по датам: выброшено дат {len(gone)} из {k}")


def step_raw(member: str, Y: int, seed: int, b: int, win: str, paths: W.Paths, dsha: str, code: str) -> np.ndarray:
    full = win == "full" and Y in W.TRAIN_YEARS
    return store.load_raw(member, Y, seed, b, dsha, code, paths.full_dir if full else paths.dev_dir)


def build_cache(keys: KeysF, win: str, paths: W.Paths, dsha: str, code: str) -> dict:
    """{(член, зерно, b): f модели на строках теста всех шагов окна подряд}; длина каждого шага обязана совпасть с числом строк теста."""
    cache = {}
    for member, seed, b in itertools.product(DF.MEMBERS, DF.SEEDS, range(1, DF.B + 1)):
        parts = []
        for Y in keys.years:
            raw = step_raw(member, Y, seed, b, win, paths, dsha, code)
            if len(raw) != len(keys.test[Y]):
                raise SystemExit(f"отказ: ряд {member} y{Y} s{seed} b{b}: {len(raw)} строк, тест шага {len(keys.test[Y])}")
            parts.append(P.f_of(raw))
        cache[(member, seed, b)] = np.concatenate(parts)
    return cache


def member_dict(keys: KeysF, cache: dict) -> dict:
    """{f3, mon, f3_s<зерно>, mon_s<зерно>}: среднее ln по b (затем по зёрнам) — код листа В17-BAG."""
    out = {}
    for member, name in (("F3", "f3"), ("MON", "mon")):
        f, per = SC.member_series(None, keys, cache, member, range(1, DF.B + 1))
        out[name] = f
        out |= {f"{name}_s{s}": v for s, v in per.items()}
    return out


def check_step2021(keys: KeysF, paths: W.Paths, dsha: str, code: str) -> float:
    """Шаг 2021 на full обучен заново (строки декабря 2021 с t⁺ в 2022 в dev-рядах нет): на строках dev (t⁺ ≤ 31.12.2021) ряды равны dev-рядам (|Δ ln f| ≤ 1e-12), иначе отказ. Возвращает max |Δ|."""
    test = keys.test[2021]
    in_dev = keys.pr["tp"].to_numpy("datetime64[ns]")[test] <= np.datetime64(W.CUTS["dev"], "ns")
    worst = 0.0
    for member, seed, b in itertools.product(DF.MEMBERS, DF.SEEDS, range(1, DF.B + 1)):
        new, old = (store.load_raw(member, 2021, seed, b, dsha, code, d) for d in (paths.full_dir, paths.dev_dir))
        if len(new) != len(test) or len(old) != int(in_dev.sum()):
            raise SystemExit(f"отказ: шаг 2021 {member} s{seed} b{b}: строк full {len(new)}/{len(test)}, dev {len(old)}/{int(in_dev.sum())}")
        worst = max(worst, float(np.abs(new[in_dev] - old).max()))
    if not worst <= W.DEV_TOL:
        raise SystemExit(f"отказ: шаг 2021 full на строках dev не равен dev-рядам: max |Δ ln f| = {worst!r}")
    return worst


def _atomic(path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def write_members(paths: W.Paths, D: pd.DataFrame, mem: dict, code: str, extra: dict) -> str:
    """Файл членов full (строки кадра + члены и члены по зёрнам) и мета с sha256 файла (+ `extra`); возвращает sha256."""
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    _atomic(paths.members, lambda t: D[["date", "ticker", "rv"]].assign(**mem).to_parquet(t, index=False))
    sha = hashlib.sha256(paths.members.read_bytes()).hexdigest()
    meta = {"sha256": sha, "rows": len(D), "models": W.N_MODELS, "code_sha256": code, "written": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    _atomic(paths.members_meta, lambda t: t.write_text(json.dumps(meta, indent=1), encoding="utf-8"))
    return sha


def members_problem(paths: W.Paths, code: str) -> str | None:
    """None, если файл членов full есть, его sha256 равен записанному в мете, а код — текущий; иначе причина (данные не читаются)."""
    if not paths.members.exists() or not paths.members_meta.exists():
        return f"нет файла членов full {paths.members.name} (сначала ворота H22-60.BAG)"
    try:
        m = json.loads(paths.members_meta.read_text(encoding="utf-8"))
    except ValueError:
        return "мета файла членов нечитаема"
    if m.get("sha256") != hashlib.sha256(paths.members.read_bytes()).hexdigest():
        return "файл членов full изменён после записи (sha256 ≠ мете)"
    return None if m.get("code_sha256") == code and m.get("models") == W.N_MODELS else "файл членов full записан для другого кода или числа моделей"


def read_members(paths: W.Paths, D: pd.DataFrame, code: str) -> dict:
    """Члены full по готовому файлу (BAGK1 и возобновление): ключи и факт RV совпали с кадром D, иначе отказ."""
    if (why := members_problem(paths, code)) is not None:
        raise SystemExit(f"отказ: {why}")
    M = pd.read_parquet(paths.members)
    M["date"] = pd.to_datetime(M["date"])
    if not (len(M) == len(D) and (M["date"].to_numpy() == D["date"].to_numpy()).all() and (M["ticker"].to_numpy() == D["ticker"].to_numpy()).all() and np.allclose(M["rv"], D["rv"], rtol=1e-12)):
        raise SystemExit("отказ: ключи файла членов full не совпали с кадром ворот")
    return {c: M[c].to_numpy(float) for c in M.columns if c not in ("date", "ticker", "rv")}
