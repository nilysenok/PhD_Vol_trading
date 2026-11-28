"""Цикл 2 гибрида, h = 1 и 22 (Р3-T4H): каналы по манифесту заморозки `FIX_h<h>.json`; h5 (`chan.py`) не затрагивается.

Канал — калиброванный ряд KAL (`kind = kal`, КЛ1; читает `chan.read_channel`) или сохранённый ряд без калибровки (`kind = raw`, КЛ0: поправка либо
не выбрана по правилу (24), либо уже внутри ряда). Сырой ряд для dev — окно full-файла по t⁺ ≤ 31.12.2021 (t⁺ — панель `kal.calc._tp_table`; walk-forward
ряд до 2021 не зависит от данных после). Канал X (и H при зёрнах) — среднее ln по зёрнам, как в `chan.read_channel`. Манифест — `CHANNELS_h<h>.json`:
у каждой роли тип, модель, вариант, id ряда и sha256 файлов dev / full; sha сверяются с диском и с `FIX_h<h>.json` там, где тот перечисляет файл.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import calc as kcalc
from models_v2.gl3v.t4c2 import chan, fixarch

ROOT = chan.ROOT
R = "data/regen/gl3v/"
ROLES = chan.ROLES
HS = (1, 22)
# роль → (тип, модель/id, вариант, [файлы full], столбцы (факт, прогноз))
SPEC = {
    1: {"H": ("kal", "HARU", "KL1", "T1U.K6x0"), "X": ("kal", "XGBH", "KL1", "T2H.Kv"),
        "L": ("raw", "LGBF2F", "KL0", "T3c5.F2f", [R + "T3/T3c5.F2f.full.h1.s0.parquet"], ("rv", "f"))},
    22: {"H": ("raw", "HARJ", "KL0", "T1-FULL-FINAL", [R + "T1/T1-FULL-FINAL_h22.parquet"], ("y", "f")),
         "X": ("raw", "XGBU", "KL0", "T2U.Kv", [R + f"U/T2U.Kv_h22_s{s}.parquet" for s in (42, 43, 44)], ("y", "F")),
         "L": ("raw", "LGBF3", "KL0", "T3c3.F3", [R + "T3/T3c3.F3.full.h22.s0.parquet"], ("rv", "f"))},
}


def manifest_path(h: int) -> Path:
    return chan.C2_DOC / f"CHANNELS_h{h}.json"


def fix_path(h: int) -> Path:
    """FIX своего коммита (архив `FIX/arhiv/`), не живой: переиздание FIX закрытые циклы не трогает (№ 222 б)."""
    return fixarch.fix_file(h)


def _kal_files(model: str, variant: str, h: int) -> dict:
    p = chan.Chan("", model, variant, h).path
    return {"dev": [str(p.relative_to(ROOT))], "full": [str(p.relative_to(ROOT)).replace(".dev.", ".full.")]}


def files_of(h: int, role: str) -> dict:
    e = SPEC[h][role]
    return _kal_files(e[1], e[2], h) if e[0] == "kal" else {"dev": list(e[4]), "full": list(e[4])}


def build_manifest(h: int) -> dict:
    """Манифест из SPEC и `FIX_h<h>.json`: sha файлов с диска, числа full рекомендованной версии; расхождение sha с FIX — `NotFrozen`."""
    fix = json.loads(fix_path(h).read_text(encoding="utf-8"))
    out = {"h": h, "source": str(fix_path(h).relative_to(ROOT)), "commit": fix["commit"], "channels": {}}
    for role in ROLES:
        e = SPEC[h][role]
        v = next(x for x in fix["versions"] if x["series_id"] == e[3] and x["recommended"])
        fs = files_of(h, role)
        shas = {k: {p: chan.sha_file(ROOT / p) for p in ps} for k, ps in fs.items()}
        for p, s in v["series"].items():
            for grp in shas.values():
                if p in grp and grp[p] != s:
                    raise chan.NotFrozen(f"{p}: sha ряда не совпал с FIX_h{h}.json")
        out["channels"][role] = {"kind": e[0], "model": e[1], "variant": e[2], "series_id": e[3], "files": shas,
                                 "fix_code_sha": v["code_sha"], "fix_m17_full": round(float(v["numbers"]["m17_full"]), 4),
                                 "fix_m17_dev": round(float(v["numbers"]["m17_dev"]), 4), "fix_role": v["role"]}
    return out


def load_manifest(h: int, path: Path | None = None) -> dict:
    """Манифест с проверкой sha всех файлов на диске и совпадения состава со SPEC; нет файла — `NotFrozen`."""
    p = Path(path or manifest_path(h))
    if not p.exists():
        raise chan.NotFrozen(f"нет манифеста {p.name}: горизонт h={h} не зафиксирован (толкование (28))")
    m = json.loads(p.read_text(encoding="utf-8"))
    for role in ROLES:
        e = m["channels"][role]
        s = SPEC[h][role]
        if (e["kind"], e["model"], e["variant"], e["series_id"]) != (s[0], s[1], s[2], s[3]):
            raise chan.NotFrozen(f"{role}: состав канала не совпал с SPEC")
        for grp in e["files"].values():
            for rel, sha in grp.items():
                if chan.sha_file(ROOT / rel) != sha:
                    raise chan.NotFrozen(f"{rel}: sha256 ряда не совпал с манифестом")
        if e["kind"] == "kal":
            chan.check_spec(chan.Chan(role, e["model"], e["variant"], h))
    return m


def _raw_dev(h: int, role: str) -> pd.DataFrame:
    """Окно dev сырого ряда: даты ≥ 2017, t⁺ ≤ 31.12.2021, факт совпал с панелью; столбцы date, ticker, rv, tp, lf, lf0."""
    e = SPEC[h][role]
    cr, cf = e[5]
    fr = []
    for rel in e[4]:
        d = pd.read_parquet(ROOT / rel).rename(columns={cr: "rv", cf: "f"})[["date", "ticker", "rv", "f"]]
        d["date"] = pd.to_datetime(d["date"])
        fr.append(d[d["date"].dt.year >= 2017].reset_index(drop=True))
    P = kcalc._tp_table()[["date", "ticker", f"y{h}", f"tp{h}"]]
    ln = []
    for i, d in enumerate(fr):
        m = d.merge(P, on=["date", "ticker"], how="left")
        if m[f"tp{h}"].isna().any() or not np.allclose(m["rv"], m[f"y{h}"], rtol=1e-9):
            raise chan.SpecMismatch(f"{e[3]} h={h}: t⁺ не найдено или факт не совпал с панелью")
        keep = (m[f"tp{h}"] <= chan.DEV_END).to_numpy()
        if i == 0:
            base = m.loc[keep, ["date", "ticker", "rv", f"tp{h}"]].rename(columns={f"tp{h}": "tp"}).reset_index(drop=True)
        elif not (m.loc[keep, "date"].values == base["date"].values).all():
            raise chan.SpecMismatch(f"{e[3]} h={h}: зёрна с разными ключами")
        ln.append(np.log(m.loc[keep, "f"].to_numpy(float)))
    a = np.vstack(ln).T
    out = base.assign(lf=a.mean(axis=1), lf0=a[:, 0]).sort_values(["date", "ticker"]).reset_index(drop=True)
    out.attrs["kal"], out.attrs["n_seeds"] = "KL0", len(fr)
    return out


def read_channel(h: int, role: str) -> pd.DataFrame:
    e = SPEC[h][role]
    if e[0] == "kal":
        return chan.read_channel(chan.Chan(role, e[1], e[2], h))
    return _raw_dev(h, role)


def frame(h: int) -> pd.DataFrame:
    """Кадр пар цикла 1 (date, ticker, y, tp, lh, lx, ll, lx42, ll42): общие ключи, t⁺ и факт трёх каналов; y > 0."""
    rd = {r: read_channel(h, r) for r in ROLES}
    base = rd["H"]
    out = base[["date", "ticker", "tp"]].assign(y=base["rv"].to_numpy(float))
    for r, (a, b) in zip(ROLES, (("lh", "lh0"), ("lx", "lx42"), ("ll", "ll42"))):
        d = rd[r]
        same = len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all()
        if not same or not np.allclose(d["rv"], base["rv"], rtol=1e-9, atol=0) or not (d["tp"].values == base["tp"].values).all():
            raise chan.SpecMismatch(f"h={h} канал {r}: ключи, t⁺ или факт не совпали с каналом H")
        out[a], out[b] = d["lf"].to_numpy(float), d["lf0"].to_numpy(float)
    out = out[out["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    out.attrs = {"n_seeds": {r: rd[r].attrs["n_seeds"] for r in ROLES}}
    return out
