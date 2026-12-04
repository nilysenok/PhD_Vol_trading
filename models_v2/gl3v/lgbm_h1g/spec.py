"""Лист В10-H1G: ворота full для H1-5.OBA («+ оба × TR», с диапазоном дня из баров M10) поверх `lgbm_h1f` (импорт без правки).

`lgbm_h1f` отказывает кандидату с барами в режиме full; этот пакет сам готовит бары full (предикат даты при чтении, `bars.py`) и открывает ворота
своей командой. Определение признаков (`lgbm_h1a.rng`, `vol`), версии, спецификация, шаги — без изменений. Здесь — только пути и константы.
"""
from __future__ import annotations

from models_v2.gl3v.lgbm_h1f import spec as S

ROOT, EXT, VOROTA, DOCS = S.ROOT, S.EXT, S.VOROTA, S.DOCS
OUT = ROOT / "data/regen/gl3v_lgbm/h1g"
VOL_OUT = S.OUT  # ряды открытой версии H1-5.VOL (только чтение)
FWD_FROM, DEV_CUT = S.FWD_FROM, S.DEV_CUT
BAR_CUT = {"dev": DEV_CUT, "full": FWD_FROM}  # бары: begin < граница (dev: дни ≤ 2021-12-30; full: begin < 2026-03-02)
BATCH = 256  # строк в пакете потокового чтения баров (≈ 2 дня баров бумаги): за границей в декодере не больше одного такого пакета
VOL_M17_FULL, VOL_ROWS = 0.364666, 39488  # открытая версия H1-5.VOL (VOROTA_REZULTAT.md): М17 full и число строк в М17
SEEDS, STEPS_DEV, STEPS_FULL = S.SEEDS, S.STEPS_DEV, S.STEPS_FULL
cand = S.cand


def paths(c: S.Cand, out=OUT, docs=DOCS, vol_out=VOL_OUT) -> dict:
    """Файлы кандидата: пути пакета `lgbm_h1f` (замок, отметка, ряды, результат) + признаки, листья, сравнение, NaN по годам; ряд VOL (чтение)."""
    p, d = S.paths(c, out, docs), docs / c.name
    p.update({"progress": out / f"{c.name}.PROGRESS", "feat": out / f"{c.name}.full.features.parquet", "listya": d / "LISTYA.csv", "compare_md": d / "SRAVNENIE.md",
              "compare_csv": d / "SRAVNENIE.csv", "nan_csv": d / "NAN_PO_GODAM.csv",
              "vol_series": vol_out / "H1-5.VOL.full.s0.parquet", "vol_parts": vol_out / "H1-5.VOL.full.parts.parquet"})
    return p
