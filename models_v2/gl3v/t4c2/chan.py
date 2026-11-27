"""Цикл 2 гибрида: каналы — калиброванные основные ряды самостоятельных моделей (толкование (30)), только dev.

Ряд канала — файл `data/regen/gl3v/KAL/KAL.<модель>.<вариант>.dev.h<h>.parquet` (пишет `models_v2.gl3v.kal`; здесь только читается).
Канал = геометрическое среднее зёрен в ln (Q-T4-1 цикла 1); рядом — первое зерно (`lx42` — зерно 42).
Состав каналов задаёт манифест заморозки (`docs/otchety/gl3v/T4/C2/CHANNELS_h<h>.json`): без него счёт запрещён (`NotFrozen`).
Правила калибровки (отказы):
- вариант канала обязан совпасть с выбранным на dev в `KAL_SEL.csv` и не быть КЛ0, если у ячейки есть варианты («калибровка включена»);
- ряд уже несёт метку `attrs["kal"]`; повторная калибровка отказывает (`kal.spec.AlreadyCalibrated`).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import calc as kcalc, spec as kspec

ROOT = Path(__file__).resolve().parents[3]
C2_DOC = ROOT / "docs/otchety/gl3v/T4/C2"
KAL_SEL = ROOT / "docs/otchety/gl3v/KAL/KAL_SEL.csv"
KAL3_SEL = ROOT / "docs/otchety/gl3v/KAL/KAL3_SEL.csv"  # простые ряды (толкование (37)), Р3-KAL3
DEV_END = pd.Timestamp("2021-12-31")
ROLES = ("H", "X", "L")


class NotFrozen(Exception):
    """Нет манифеста заморозки каналов горизонта или он не сходится с файлами."""


class SpecMismatch(Exception):
    """Канал не совпадает с основной спецификацией ячейки (вариант калибровки, метка ряда)."""


@dataclass(frozen=True)
class Chan:
    role: str
    model: str
    variant: str
    h: int

    @property
    def path(self) -> Path:
        return kspec.KAL_DATA / f"KAL.{self.model}.{self.variant}.dev.h{self.h}.parquet"


def manifest_path(h: int) -> Path:
    return C2_DOC / f"CHANNELS_h{h}.json"


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def selected_variant(model: str, h: int, sel: Path = KAL_SEL) -> str:
    """Вариант калибровки, выбранный на dev по правилу (24) для ячейки; КЛ0 — «ни один не принят» или поправка уже в ряде."""
    d = pd.read_csv(sel)
    r = d[(d["model"] == model) & (d["h"] == h)]
    if r.empty and Path(sel) == KAL_SEL:  # ячейки простых версий (LGBU5) — в KAL3_SEL.csv (Р3-T4R, толкование (37))
        d = pd.read_csv(KAL3_SEL)
        r = d[(d["model"] == model) & (d["h"] == h)]
    if len(r) != 1:
        raise SpecMismatch(f"{model} h={h}: строк в KAL_SEL {len(r)}")
    return str(r["selected"].iloc[0])


def check_spec(ch: Chan, sel: Path = KAL_SEL) -> None:
    """Канал обязан быть основной спецификацией ячейки: вариант = выбранный на dev; КЛ0 — только если у ячейки нет допустимых вариантов."""
    c = next((x for x in kspec.CELLS if x.model == ch.model and x.h == ch.h), SimpleNamespace(variants=(), included=False))  # LGBU5 в `kal.spec` нет — правка в t4c2, не в kal
    want = selected_variant(ch.model, ch.h, sel)
    if ch.variant != want:
        raise SpecMismatch(f"{ch.model} h={ch.h}: вариант {ch.variant}, выбранный на dev {want}")
    if ch.variant == "KL0" and c.variants and not c.included:
        raise SpecMismatch(f"{ch.model} h={ch.h}: канал без калибровки при включённой калибровке")


def read_channel(ch: Chan) -> pd.DataFrame:
    """Кадр date, ticker, rv, tp, lf (среднее ln по зёрнам), lf0 (первое зерно); attrs['kal'] — вариант (метка калибровки)."""
    d = pd.read_parquet(ch.path)
    attrs = dict(d.attrs)
    d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
    d.attrs = attrs
    if d.attrs.get("kal") != ch.variant:
        raise SpecMismatch(f"{ch.path.name}: метка калибровки {d.attrs.get('kal')!r}, ожидается {ch.variant!r}")
    cols = sorted(c for c in d.columns if c.startswith("f_s"))
    if not cols or d["tp"].max() > DEV_END or d["date"].max() > DEV_END:
        raise SpecMismatch(f"{ch.path.name}: нет зёрен или выход за dev")
    ln = np.log(d[cols].to_numpy(float))
    out = d[["date", "ticker", "rv", "tp"]].assign(lf=ln.mean(axis=1), lf0=ln[:, 0])
    out.attrs["kal"] = ch.variant
    out.attrs["n_seeds"] = len(cols)
    return out


def recalibrate(df: pd.DataFrame, variant: str, cell: kspec.Cell) -> pd.DataFrame:
    """Повторная калибровка канала: для калиброванного ряда всегда `AlreadyCalibrated` (делегирует `kal.calc.calibrate`)."""
    d = df.assign(f=np.exp(df["lf"]))
    d.attrs = dict(df.attrs)
    return kcalc.calibrate(d, variant, cell)


def load_manifest(h: int, path: Path | None = None) -> dict:
    """{роль: Chan} из манифеста: у каждой роли модель, вариант и sha256 файла ряда; sha обязан совпасть с диском."""
    p = Path(path or manifest_path(h))
    if not p.exists():
        raise NotFrozen(f"нет манифеста {p.name}: горизонт h={h} не зафиксирован (толкование (28))")
    m = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for role in ROLES:
        e = m["channels"][role]
        ch = Chan(role, e["model"], e["variant"], h)
        if sha_file(ch.path) != e["sha256"]:
            raise NotFrozen(f"{ch.path.name}: sha256 ряда не совпал с манифестом")
        check_spec(ch)
        out[role] = ch
    return out


def frame(chans: dict) -> pd.DataFrame:
    """Кадр пар в формате цикла 1 (`c1_data.frame`): date, ticker, y, tp, lh, lx, ll, lx42, ll42; общие ключи и факт у трёх каналов; y > 0."""
    rd = {r: read_channel(chans[r]) for r in ROLES}
    base = rd["H"]
    out = base[["date", "ticker", "tp"]].assign(y=base["rv"].to_numpy(float))
    for r, (a, b) in zip(ROLES, (("lh", "lh0"), ("lx", "lx42"), ("ll", "ll42"))):
        d = rd[r]
        same = len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all()
        if not same or not np.allclose(d["rv"], base["rv"], rtol=1e-9, atol=0) or not (d["tp"].values == base["tp"].values).all():
            raise SpecMismatch(f"канал {r}: ключи, t⁺ или факт не совпали с каналом H")
        out[a], out[b] = d["lf"].to_numpy(float), d["lf0"].to_numpy(float)
    out = out[out["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    out.attrs = {"n_seeds": {r: rd[r].attrs["n_seeds"] for r in ROLES}}
    return out
