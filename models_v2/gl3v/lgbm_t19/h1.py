"""h1 (H1-5.VOL, H1-5.OBA): цепочка «+ признаки» (RG4 + K1p) и TR-звено, ансамбль ½ + ½; шаги 2018 (только ES-блок 2017 для K1p) и 2019 (тест).

Функции шага — `lgbm_h1f.pipe` (`chain`, `tr`, `combine`), `t3c10.fit.fit_step`, `t3.eng.make_split` без правки. Своё: чтение с границей 2019-12-30, бары M10 до 2019-12-30 (OBA),
вариант (б) TR «без дообучения на 2018» (`fit_step(refit=False)`), проверка границ шага 2019, сохранение рядов по зёрнам с возобновлением.
Вариант (а) — финальная TR на всех парах t⁺ ≤ 2018-12-31 с n* = best_iteration (как версия; печатный протокол допускает дообучение на валидации, RAZVEDKA.md п. 3).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard, rng, vol
from models_v2.gl3v.lgbm_h1b import tr as w1b
from models_v2.gl3v.lgbm_h1f import pipe
from models_v2.gl3v.lgbm_h1f import spec as S
from models_v2.gl3v.lgbm_t19 import cut
from models_v2.gl3v.t3 import c2core, eng
from models_v2.gl3v.t3c10 import fit as t3fit

YEARS = (2018, 2019)  # 2018 — шаг, чей ES-блок (год 2017) даёт K1p шага 2019; тест — только 2019
FIT_END, ES_END = pd.Timestamp("2017-12-31"), cut.D_STAR
OUT = Path(__file__).resolve().parents[3] / "data/regen/gl3v_lgbm/t19"


def cand(name: str) -> S.Cand:
    return S.cand(name)


def bars_table(ext: Path) -> pd.DataFrame:
    """(date, ticker, lx, lx5): бары M10 с begin < 2019-12-31 (предикат при чтении `rng.load_bars`)."""
    return pd.concat([rng.lx_feats(rng.load_bars(Path(ext), t, cut.LIMIT), k).assign(ticker=t) for k, t in enumerate(data.TICKERS)], ignore_index=True)


def features(c: S.Cand, panel: pd.DataFrame, ext: Path) -> pd.DataFrame:
    """(date, ticker) + признаки кандидата: объём из панели, диапазон — из баров ≤ 2019-12-30 (только OBA)."""
    F = vol.volume_feats(panel)
    if c.bars:
        F = F.merge(bars_table(ext), on=["date", "ticker"], how="left", validate="one_to_one")
    F = F[["date", "ticker"] + list(c.names)].sort_values(["ticker", "date"]).reset_index(drop=True)
    cut.check_max(F, ("date",), "таблица признаков")
    return F


def prepare(c: S.Cand, ext: Path = cut.EXT, log: list | None = None) -> tuple:
    """((pr, X, y, off, valid, cols), матрица признаков кандидата): панель и признаки читаются с предикатом даты; в памяти нет дат > 2019-12-30."""
    sp = pipe.spec_full()
    with cut.source(ext) as sh:
        inp = c2core.matrix2(1, sp["feat"], "ln", "dev")
        panel = data.load("dev", "diss")
    if log is not None:
        log.extend(sh.calls)
    cut.check_pairs(inp[0], "панель пар")
    cut.check_n_test(inp[0], "панель пар h1")
    cut.check_panel(panel)
    return inp, pipe.matrix(c, inp, features(c, panel, ext))


def protocol_problems(pr: pd.DataFrame, sp: dict, Y: int = cut.Y_TEST) -> list:
    """Границы шага Y = 2019 отдельного прогона: обучение t⁺ ≤ 2017-12-31, остановка — блок 2018 с t⁺ ≤ 2018-12-31, финальная — все пары t⁺ ≤ 2018-12-31, тест — год Y без даты > 2019-12-30."""
    fit, es, test, ref = eng.make_split(pr, Y, sp)
    tp, dt, bad = pr["tp"], pr["date"], []
    if len(fit) and tp[fit].max() > FIT_END:
        bad.append("обучение первой модели: t⁺ позже 2017-12-31")
    if len(es) and (tp[es].max() > ES_END or dt[es].max() > ES_END):
        bad.append("блок остановки: пара 2019 года (t⁺ или дата позже 2018-12-31)")
    if set(fit) & set(es):
        bad.append("блок остановки в обучении")
    if len(ref) == 0 or tp[ref].max() > ES_END or dt[ref].max() > ES_END or set(ref) & set(test):
        bad.append("финальная модель (а): пара 2019 года в обучении")
    if len(test) and (dt[test].min().year != Y or dt[test].max() > cut.LAST):
        bad.append("тест не год 2019 или дата позже 2019-12-30")
    return bad


def b_problems(pr: pd.DataFrame, fit, Y: int) -> list:
    """Вариант (б): обучение — только пары с t⁺ ≤ 31.12.(Y−2) (для 2019 — 2017-12-31); пара t⁺ 2018 года в обучении — нарушение."""
    return [f"шаг {Y} (б): обучение содержит t⁺ позже 31.12.{Y - 2}"] if len(fit) and pr.loc[fit, "tp"].max() > pd.Timestamp(Y - 2, 12, 31) else []


def k1p_problems(es: pd.DataFrame) -> list:
    """Блок остановки, по остаткам которого считается K1p: даты не позже 2018-12-31 (пары 2019 года в оценке поправки — нарушение)."""
    return [f"ES-блок K1p содержит дату {pd.to_datetime(es['date']).max().date()} позже 2018-12-31"] if len(es) and pd.to_datetime(es["date"]).max() > ES_END else []


def tr_first(inp, X2: np.ndarray, sp: dict, seed: int, threads: int, years: tuple) -> tuple:
    """Вариант (б): TR без дообучения на 2018 — прогноз теста первой моделью (обучение t⁺ ≤ 2017-12-31, остановка по блоку 2018). (кадр с t⁺, ES-прогноз, мета)."""
    pr, _, y, _, _, _ = inp
    sp = {**sp, "hp": {**sp["hp"], "n_jobs": threads}}
    parts = []
    for Y in years:
        fit, es, test, ref = eng.make_split(pr, Y, sp)
        bad = w1b.split_problems(pr, fit, es, ref, test, Y) + b_problems(pr, fit, Y)
        if bad:
            raise guard.DevError(f"шаг {Y}: {bad}")
        parts.append(t3fit.fit_step(pr, X2, y, Y, sp, seed, False))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True).merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    return fc, pd.concat([q["es"] for q in parts], ignore_index=True), [q["meta"] for q in parts]


def path_of(c: S.Cand, seed: int, out: Path = OUT) -> Path:
    return out / f"{c.name}.t19.s{seed}.parquet"


def train_seed(c: S.Cand, seed: int, ext: Path = cut.EXT, out: Path = OUT, prep: tuple | None = None, log: list | None = None) -> str:
    """Одно зерно: обучения шагов 2018–2019 (цепочка 2, TR (а) 4, TR (б) 2) → parquet частей (chain, tr_a, tr_b, es). Готовый файл не пересчитывается."""
    pq = path_of(c, seed, out)
    if pq.exists():
        return "cached"
    inp, X2 = prep or prepare(c, ext, log)
    sp = pipe.spec_full()
    bad = protocol_problems(inp[0], sp)
    if bad:
        raise guard.DevError(f"протокол T19: {bad}")
    ch, m1 = pipe.chain(inp, X2, sp, seed, cut.THREADS, YEARS)
    ta, es, m2 = pipe.tr(inp, X2, sp, seed, cut.THREADS, YEARS)
    tb, es_b, m3 = tr_first(inp, X2, sp, seed, cut.THREADS, YEARS)
    if not np.allclose(es["f_es"].to_numpy(), es_b["f_es"].to_numpy(), rtol=1e-12, atol=0):
        raise RuntimeError("ES-прогнозы первой модели (а) и (б) расходятся")
    bad = k1p_problems(es)
    if bad:
        raise guard.DevError(f"протокол T19: {bad}")
    parts = {"chain": ch, "tr_a": ta, "tr_b": tb, "es": es.rename(columns={"f_es": "f"})}
    df = pd.concat([d.assign(part=k) for k, d in parts.items()], ignore_index=True)
    cut.check_max(df, ("date",), "ряды зерна")
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq.with_suffix(".tmp"))
    pq.with_suffix(".tmp").replace(pq)
    pq.with_suffix(".json").write_text(json.dumps({"cand": c.name, "seed": seed, "limit": str(cut.LIMIT.date()), "meta": {"chain": m1, "tr_a": m2, "tr_b": m3}}, indent=1, default=float))
    return "done"


def load_parts(c: S.Cand, out: Path = OUT) -> tuple:
    """({зерно: части}, …) из сохранённых файлов: chain, tr_raw (а), tr_raw (б), es — как кадры по зёрнам."""
    got = {k: {} for k in ("chain", "tr_a", "tr_b", "es")}
    for s in cut.SEEDS:
        df = pd.read_parquet(path_of(c, s, out))
        for k in got:
            d = df[df["part"] == k].drop(columns="part").reset_index(drop=True)
            got[k][s] = d.rename(columns={"f": "f_es"}) if k == "es" else d
    return got


def assemble(parts: dict, variant: str = "a") -> dict:
    """Ряды 2019 по зёрнам: ансамбль ½ ln цепочки + ½ ln TR_K1p (вариант a | b) и части; K1p шага 2019 — по ES-блоку шага 2018 (`post.apply_k`)."""
    raw = parts["tr_a" if variant == "a" else "tr_b"]
    comb = pipe.combine(parts["chain"], raw, parts["es"])
    y19 = lambda d: d[pd.to_datetime(d["date"]).dt.year == cut.Y_TEST].reset_index(drop=True)  # noqa: E731
    return {"ens": {s: y19(d) for s, d in comb["ens"].items()}, "tr_k1p": {s: y19(d) for s, d in comb["tr_k1p"].items()},
            "chain": {s: y19(d) for s, d in parts["chain"].items()}}
