"""Ячейки ступеней T19p / T19s / T19sp (+ справки _0) — см. `st16_stages`. Запуск (числа на full и 2019 не печатаются: печатается только число записанных / готовых ячеек):

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st16_cell [--stupen T19p,T19s,...]

Ряд формы источника строится так же, как в dev-оценке (`ocenka.form_frames` после `st14_forms.enable()`: одиннадцать форм), затем слой — по всем 17 бумагам вместе (срез — внутри даты,
PIT-параметры — по закрытым парам пула t⁺ ≤ d). Значение строки даты d зависит только от строк с датой ≤ d и RV панели до d включительно (тест «будущее не влияет»).
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import consts, ocenka, st14_forms, store, st16_layers as L, st16_stages as S
from .consts import CELLS

KEYS = ["ticker", "date", "tdate", "rv"]


def anchors_of(K: pd.DataFrame, panel: pd.DataFrame) -> tuple:
    """(ln m252, g504) по строкам K (ticker, date): якоря панели RV на дату строки, окно до неё включительно; нет якоря — NaN."""
    A = L.roll_anchors(panel).set_index(["ticker", "date"])
    idx = pd.MultiIndex.from_frame(K[["ticker", "date"]])
    am, ag = A["am"].reindex(idx).to_numpy(), A["ag"].reindex(idx).to_numpy()
    with np.errstate(divide="ignore"):
        return np.log(am), ag


def apply_layers(K: pd.DataFrame, forms: dict, panel: pd.DataFrame) -> dict:
    """K — строки пула (ticker, date, tdate, rv), forms — {форма: ряд f той же длины и порядка}. Возвращает {форма: three_stages(...)}: S1, S2, S3 и параметры k1, w2, k3."""
    la, g = anchors_of(K, panel)
    d, tp = K["date"].to_numpy("datetime64[ns]"), K["tdate"].to_numpy("datetime64[ns]")
    pr, dt = L.Pairs(d, tp, K["rv"].to_numpy()), L.Dates(d)
    return {name: L.three_stages(pr, dt, np.asarray(f, float), la, g) for name, f in forms.items()}


def pick(res: dict, stage: str) -> tuple:
    """(f, pa, pb) слоя ступени: T19p — S1 (κ); T19s — S2 (w); T19sp — S3 (w среза, κ пола)."""
    layer = S.ST16[stage]["layer"]
    nan = np.full(len(res["S1"]), np.nan)
    return {"S1": (res["S1"], res["k1"], nan), "S2": (res["S2"], res["w2"], nan), "S3": (res["S3"], res["w2"], res["k3"])}[layer]


def source_rows(source: str, root=CELLS) -> pd.DataFrame:
    """Все строки ячеек источника h22, якоря 2017…2025 (читаются целиком — для расчёта слоя; на экран ничего не выводится)."""
    rows = ocenka.read_stage(source, S.H, consts.ANCHORS, None, root, strict=False)  # после st14_forms.enable(): без остатков Т2в форма T2v не строится
    if rows is None:
        raise SystemExit(f"источник {source} h22 не готов")
    rows = rows.reset_index(drop=True)
    if not (rows["date"].dt.year.between(S.FIRST, consts.ANCHORS[-1])).all():
        raise SystemExit("в источнике строка вне якорей 2017–2025")
    return rows


def load_panel() -> pd.DataFrame:
    p = pd.read_parquet(consts.MATRIX, columns=["date", "ticker", "rv"])
    return p[p["ticker"].isin(data.TICKERS)].reset_index(drop=True)


def stage_frame(rows: pd.DataFrame, res: dict, stage: str) -> pd.DataFrame:
    """Строки ступени: ключи + f_<форма>, pa_<форма>, pb_<форма> для каждой формы."""
    out = rows[KEYS].copy()
    for name, r in res.items():
        f, pa, pb = pick(r, stage)
        out[f"f_{name}"], out[f"pa_{name}"], out[f"pb_{name}"] = f, pa, pb
    return out


def build(stages: list, root=CELLS, panel: pd.DataFrame | None = None) -> int:
    """Считает и записывает ячейки ступеней (готовые с тем же ключом пропускаются). Возвращает число записанных ячеек."""
    S.register()
    st14_forms.enable()
    panel = load_panel() if panel is None else panel
    ctx, written = S.make_ctx(ocenka.FORMS), 0
    for src in sorted({S.ST16[s]["source"] for s in stages}):
        rows = source_rows(src, root)
        fr = ocenka.form_frames(rows)
        res = apply_layers(rows, {n: f["f"].to_numpy() for n, f in fr.items()}, panel)
        for stage in [s for s in stages if S.ST16[s]["source"] == src]:
            out = stage_frame(rows, res, stage)
            for year in consts.ANCHORS:
                for t in data.TICKERS:
                    k = S.key(ctx, stage, t, year, root)
                    if k is None or store.is_done(stage, t, S.H, year, k, root):
                        continue
                    part = out[(out["ticker"] == t) & (out["date"].dt.year == year)].reset_index(drop=True)
                    store.save(part, {"stage": stage, "ticker": t, "h": S.H, "year": year, "forms": list(fr), "source": src, "n_rows": len(part)}, k, root)
                    written += 1
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    stages = a.stupen.split(",") if a.stupen else list(S.ORDER)
    n = build(stages)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} st16_cell: ступеней {len(stages)}, записано ячеек {n}")


if __name__ == "__main__":
    main()
