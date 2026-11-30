"""Р7-K10, K10-5: full цикла 10 (шкала О, 2017–2025, ключи FIX = снимок C8) — только для принятого на dev; ничего не подбирается (Ж-315, (70)). По образцу `t4c9/full9.py`.

  python3 -W ignore -m models_v2.gl3v.t4c10.full10 --dry-run <h>   входы full, sha, сверка dev-части без записи
  python3 -W ignore -m models_v2.gl3v.t4c10.full10 reg <h>         регистрация пар `T4C10H<h>.F.full` и `T4C10H<h>.C2k.full` (scope full) ДО счёта; не принято на dev — отказ
  python3 -W ignore -m models_v2.gl3v.t4c10.full10 calc <h>        счёт -> `T4C10H<h>.F.full_h<h>.parquet` и `T4C10H<h>.C2k.full_h<h>.json` (новые файлы) -> результаты в реестр

Принятая на dev ступень пересчитывается ТЕМ ЖЕ кодом (`ser10`, годовой проход R по годам 2017–2025; параметры — не из dev, переоценка 1 января каждого года по закрытым парам); принятая — F1, HG или INT (h1) либо HD22 (h22).
Входы — те же замороженные входы (`kadr10.PIN`) и кадр full (`kadr10.frame(h, "full")`; даты ≤ 2025-12-31, ≥ 2026-03-02 не читаются). Dev-часть ln F обязана равняться ряду F единицы dev побитно (иначе отказ).
к2 full — N перестановок как на dev (`perm10`, блок 22, seed 1…N). C1k full не считается (в рядах снимка нет, ❓ — запись в `C10_FULL.md`). Файлы — только новые (`os.link`); повтор тем же содержимым — «уже записан», иным — отказ."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import calc10 as CA, io10 as IO, kadr10 as K, perm10 as PM, reg10 as RG, ser10 as SE
from models_v2.gl3v.t4c4 import tabs

T4 = IO.OUT
CYCLE = "C10"
CHAINS = {1: ("F1", "HG", "INT"), 22: ("HD22",)}


class NotAccepted(Exception):
    """На dev ничего не принято: full-пар нет, F ≡ B0."""


class NotRegistered(Exception):
    """Сторож: full-пара не зарегистрирована до счёта, sha не сошлись или результат уже записан."""


def pair_ids(h: int) -> tuple:
    return f"T4C10H{h}.F.full", f"T4C10H{h}.C2k.full"


def full_path(h: int, out: Path = T4) -> Path:
    return Path(out) / f"T4C10H{h}.F.full_h{h}.parquet"


def c2_path(h: int, out: Path = T4) -> Path:
    return Path(out) / f"T4C10H{h}.C2k.full_h{h}.json"


def accepted(h: int, out: Path = T4) -> str:
    from models_v2.gl3v.t4c10 import rep10
    if h not in CHAINS:
        raise NotAccepted(f"h{h}: full цикла 10 для этого h не считается")
    f = rep10.load_unit(h, out)["f_name"]
    if f == "B0":
        raise NotAccepted(f"h{h}: на dev ничего не принято: full не считается, F ≡ B0")
    if f not in CHAINS[h]:
        raise NotAccepted(f"h{h}: full для ступени {f} не реализован")
    return f


def inputs_sha() -> str:
    return hashlib.sha256("".join(f"{k}:{v}" for k, v in sorted(K.PIN.items())).encode()).hexdigest()


def params_sha(h: int, out: Path = T4) -> str:
    unit = hashlib.sha256(IO.unit_path(h, out).read_bytes()).hexdigest()
    return hashlib.sha256(f"{RG.params_sha()}:{inputs_sha()}:{unit}".encode()).hexdigest()


def note_of(h: int, f: str, kind: str) -> str:
    base = f"гибрид цикл 10 h{h}, full 2017–2025 (шкала О), принятая ступень {f} (код цикла, годовая переоценка 1 января по закрытым парам); не выбор (70)"
    return base if kind == "F" else f"{base}; контроль к2: {PM.n_perm(h, f)} перестановок блоками по 22"


def register(h: int, path: Path = reestr.REESTR, out: Path = T4, dry: bool = False) -> list:
    f = accepted(h, out)                                                       # непринятый — отказ до записи
    RG.pin_check()
    sc, sp = RG.code_sha(), params_sha(h, out)
    ids = pair_ids(h)
    have = {(r["id"], r["h"]) for r in reestr.read(path)}
    if any((i, str(h)) in have for i in ids):
        raise reestr.RegistryError(f"{ids}: пара уже зарегистрирована")
    if not dry:
        for i, kind in zip(ids, ("F", "C2k")):
            reestr.register(i, "T4", CYCLE, "full", sc, sp, note_of(h, f, kind), path, h=h)
    return list(ids)


def guard(h: int, path: Path = reestr.REESTR, out: Path = T4) -> None:
    """Перед счётом: обе пары в реестре с текущими sha, результатов нет."""
    rows = reestr.read(path)
    for i in pair_ids(h):
        mine = [r for r in rows if r["id"] == i and r["h"] == str(h)]
        reg = [r for r in mine if r["kind"] == "reg"]
        if not reg:
            raise NotRegistered(f"{i}: не зарегистрировано до расчёта")
        if reg[0]["code_sha"] != RG.code_sha() or reg[0]["params_sha"] != params_sha(h, out):
            raise NotRegistered(f"{i}: code_sha или params_sha не совпали с регистрацией")
        if any(r["kind"] == "res" for r in mine):
            raise NotRegistered(f"{i}: результат уже записан, повторный счёт отказан")


def series(h: int, f: str, fr: dict) -> dict:
    """{B0, K, F} ln рядов на кадре full (F — принятая ступень, пересчитана кодом цикла)."""
    lnf = SE.h1_series(fr, want=(f,))[0][f] if h == 1 else SE.h22_series(fr, with_c1k=False)[f]
    return {"B0": fr["b0"], "K": fr["lk"], "F": lnf}


def build(h: int, f: str, fr: dict) -> pd.DataFrame:
    s = series(h, f, fr)
    return fr["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).assign(lnf=s["F"], lb0=s["B0"], lk=s["K"])


def check_dev_part(h: int, df: pd.DataFrame, out: Path = T4) -> list:
    """Dev-часть full обязана равняться ряду F единицы dev побитно (на строках единицы)."""
    from models_v2.gl3v.t4c10 import rep10
    u = rep10.load_unit(h, out)
    a = u["key"][["date", "ticker"]].reset_index(drop=True).assign(lnf=np.asarray(u["series"]["F"], float))
    m = a.merge(df[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left", suffixes=("_a", "_n"))
    if m["lnf_n"].isna().any():
        return [f"строк dev нет в full: {int(m['lnf_n'].isna().sum())}"]
    if not np.array_equal(m["lnf_a"].to_numpy(float).view(np.int64), m["lnf_n"].to_numpy(float).view(np.int64)):
        return [f"ln F full ≠ ряду F единицы dev на {int((m['lnf_a'].to_numpy() != m['lnf_n'].to_numpy()).sum())} из {len(m)} строк dev"]
    return []


def c2_full(h: int, f: str, fr: dict, f_lnf: np.ndarray) -> dict:
    """к2 full: N перестановок (блок 22, seed 1…N), цепочка пересчитывается целиком; p по М17 full (решение) и D1 full."""
    t = tabs.tables(fr["key"], {"F": f_lnf}, "full")
    f_sc = {"m17": float(t["m17"]["F"]), "d1": float(t["d1"]["F"])}

    def score(sd: int) -> dict:
        tt = tabs.tables(fr["key"], {"F": CA._chain_lnf(fr, f, sd)}, "full")
        return {"m17": float(tt["m17"]["F"]), "d1": float(tt["d1"]["F"])}

    return PM.c2k(score, f_sc, PM.n_perm(h, f)) | {"m17_f": f_sc["m17"], "d1_f": f_sc["d1"]}


def meta_now(h: int, f: str) -> dict:
    return dict(id=pair_ids(h)[0], code_sha=RG.code_sha(), inputs_sha=inputs_sha(), window="full 2017-2025, шкала О, ключи full цикла 8", status=f"цикл 10 h{h}, принятая ступень {f}, не выбор (70)", chain=f)


def _link(tmp: Path, path: Path) -> str:
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def write_series(path: Path, df: pd.DataFrame, meta: dict) -> str:
    t = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), **{k.encode(): str(v).encode() for k, v in meta.items()}})
    if path.exists():
        old = pq.read_table(path)
        same = old.schema.metadata and all((old.schema.metadata.get(k.encode()) or b"").decode() == str(v) for k, v in meta.items())
        if same and old.equals(t.replace_schema_metadata(old.schema.metadata)):
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    pq.write_table(t, tmp)
    return _link(tmp, path)


def write_json(path: Path, obj: dict) -> str:
    s = json.dumps(obj, sort_keys=True, default=float, ensure_ascii=False)
    if path.exists():
        if path.read_text(encoding="utf-8") == s:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(s, encoding="utf-8")
    return _link(tmp, path)


def read_series(h: int, out: Path = T4) -> tuple:
    t = pq.read_table(full_path(h, out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def read_c2(h: int, out: Path = T4) -> dict:
    return json.loads(c2_path(h, out).read_text(encoding="utf-8"))


def dry_run(h: int, out: Path = T4) -> tuple:
    f = accepted(h, out)
    fr = K.frame(h, "full")
    df = build(h, f, fr)
    if bad := check_dev_part(h, df, out):
        raise K.SpecMismatch(f"h{h}: " + "; ".join(bad))
    return fr, df, f


def calc(h: int, path=reestr.REESTR, out: Path = T4, log=print) -> pd.DataFrame:
    accepted(h, out)
    guard(h, path, out)                                                         # зарегистрировано до расчёта, sha сходятся, результатов нет
    fr, df, f = dry_run(h, out)
    c2 = c2_full(h, f, fr, df["lnf"].to_numpy(float))
    log(f"h{h}: {write_series(full_path(h, out), df, meta_now(h, f))}; {write_json(c2_path(h, out), c2 | dict(n_in=int(fr['n_in']), n_rows=len(df), chain=f))}")
    t = tabs.tables(fr["key"], {"F": df["lnf"].to_numpy()}, "full")
    fid, cid = pair_ids(h)
    reestr.record(fid, float(t["d1"]["F"]), path, h=h)
    reestr.record(cid, float(np.mean(c2["d1_perm"])), path, h=h)
    return df


def main(a: list) -> None:
    if len(a) == 2 and a[0] in ("reg", "calc", "--dry-run") and a[1].isdigit() and int(a[1]) in CHAINS:
        h = int(a[1])
        if a[0] == "reg":
            print("зарегистрировано:", register(h))
        elif a[0] == "calc":
            print("full", h, "строк", len(calc(h)))
        else:
            fr, df, f = dry_run(h)
            print("dry-run ок, ступень", f, "строк", len(df), "вход другого горизонта", fr["n_in"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
