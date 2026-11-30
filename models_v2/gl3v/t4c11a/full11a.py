"""Р7-K11A, K11A-5: full цикла 11А h1 (шкала О, 2017–2025, ключи FIX = снимок C8) — только для принятого на dev; ничего не подбирается (Ж-315, (70)). По образцу `t4c10/full10.py`.

  python3 -W ignore -m models_v2.gl3v.t4c11a.full11a --dry-run   входы full, sha, сверка dev-части — только принятой ступени, без записи
  python3 -W ignore -m models_v2.gl3v.t4c11a.full11a reg         регистрация пар `T4C11AH1.F.full` и `T4C11AH1.C2k.full` (scope full) ДО счёта; ничего не принято — отказ без записи
  python3 -W ignore -m models_v2.gl3v.t4c11a.full11a calc        счёт -> `T4C11AH1.F.full_h1.parquet` и `T4C11AH1.C2k.full_h1.json` (новые файлы) -> результаты в реестр

Принятая на dev ступень (HGN или A3N) пересчитывается ТЕМ ЖЕ кодом (`ser11a`, проход R по годам 2017–2025; точка каждого года — по своему пулу закрытых пар, помесячная переоценка в точке года);
входы — замороженные (PIN `kadr11a`) и кадр full (`kadr11a.frame("full")`; даты ≤ 2025-12-31, ≥ 2026-03-02 не читаются). Dev-часть ln F обязана равняться ряду F единицы dev побитно (иначе отказ).
к2 full — 19 перестановок как на dev. Файлы — только новые (`os.link`); повтор тем же содержимым — «уже записан», иным — отказ. Если на dev ничего не принято, full не считается (`NotAccepted`)."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import perm10 as PM
from models_v2.gl3v.t4c11a import calc11a as CA, io11a as IO, kadr11a as K, ladder11a as LD, reg11a as RG, ser11a as SE
from models_v2.gl3v.t4c4 import tabs

T4 = IO.OUT
CYCLE = "C11A"


class NotAccepted(Exception):
    """На dev ничего не принято: full-пар нет, F ≡ B0."""


class NotRegistered(Exception):
    """Сторож: full-пара не зарегистрирована до счёта, sha не сошлись или результат уже записан."""


def pair_ids() -> tuple:
    return "T4C11AH1.F.full", "T4C11AH1.C2k.full"


def full_path(out: Path = T4) -> Path:
    return Path(out) / "T4C11AH1.F.full_h1.parquet"


def c2_path(out: Path = T4) -> Path:
    return Path(out) / "T4C11AH1.C2k.full_h1.json"


def accepted(out: Path = T4) -> str:
    f = IO.load_unit(out)["f_name"]
    if f == "B0":
        raise NotAccepted("на dev ничего не принято: full не считается, F ≡ B0")
    if f not in LD.CHAINS:
        raise NotAccepted(f"full для ступени {f} не реализован")
    return f


def inputs_sha() -> str:
    return hashlib.sha256("".join(f"{k}:{v}" for k, v in sorted(K.all_pins().items())).encode()).hexdigest()


def params_sha(out: Path = T4) -> str:
    unit = hashlib.sha256(IO.unit_path(out).read_bytes()).hexdigest()
    return hashlib.sha256(f"{RG.params_sha()}:{inputs_sha()}:{unit}".encode()).hexdigest()


def note_of(f: str, kind: str) -> str:
    base = f"гибрид цикл 11А h1, full 2017–2025 (шкала О), принятая ступень {f} (код цикла, проход R по годам, помесячная переоценка в точке года); не выбор (70)"
    return base if kind == "F" else f"{base}; контроль к2: {LD.N_PERM} перестановок блоками по 22"


def register(path: Path = reestr.REESTR, out: Path = T4, dry: bool = False) -> list:
    f = accepted(out)                                                          # непринятый — отказ до записи
    RG.pin_check()
    sc, sp, ids = RG.code_sha(), params_sha(out), pair_ids()
    have = {(r["id"], r["h"]) for r in reestr.read(path)}
    if any((i, "1") in have for i in ids):
        raise reestr.RegistryError(f"{ids}: пара уже зарегистрирована")
    if not dry:
        for i, kind in zip(ids, ("F", "C2k")):
            reestr.register(i, "T4", CYCLE, "full", sc, sp, note_of(f, kind), path, h=1)
    return list(ids)


def guard(path: Path = reestr.REESTR, out: Path = T4) -> None:
    """Перед счётом: обе пары в реестре с текущими sha, результатов нет."""
    rows = reestr.read(path)
    for i in pair_ids():
        mine = [r for r in rows if r["id"] == i and r["h"] == "1"]
        reg = [r for r in mine if r["kind"] == "reg"]
        if not reg:
            raise NotRegistered(f"{i}: не зарегистрировано до расчёта")
        if reg[0]["code_sha"] != RG.code_sha() or reg[0]["params_sha"] != params_sha(out):
            raise NotRegistered(f"{i}: code_sha или params_sha не совпали с регистрацией")
        if any(r["kind"] == "res" for r in mine):
            raise NotRegistered(f"{i}: результат уже записан, повторный счёт отказан")


def series(f: str, fr: dict) -> dict:
    """{B0 = HG, HH, K, F} ln рядов на кадре full (F — принятая ступень, пересчитана кодом цикла)."""
    return {"B0": fr["hg"], "HH": fr["hh"], "K": fr["lk"], "F": SE.h1_series(fr, want=(f,))[0][f]}


def build(f: str, fr: dict) -> pd.DataFrame:
    s = series(f, fr)
    return fr["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).assign(lnf=s["F"], lb0=s["B0"], lhh=s["HH"], lk=s["K"])


def check_dev_part(df: pd.DataFrame, out: Path = T4) -> list:
    """Dev-часть full обязана равняться ряду F единицы dev побитно (на строках единицы)."""
    u = IO.load_unit(out)
    a = u["key"][["date", "ticker"]].reset_index(drop=True).assign(lnf=np.asarray(u["series"]["F"], float))
    m = a.merge(df[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left", suffixes=("_a", "_n"))
    if m["lnf_n"].isna().any():
        return [f"строк dev нет в full: {int(m['lnf_n'].isna().sum())}"]
    if not np.array_equal(m["lnf_a"].to_numpy(float).view(np.int64), m["lnf_n"].to_numpy(float).view(np.int64)):
        return [f"ln F full ≠ ряду F единицы dev на {int((m['lnf_a'].to_numpy() != m['lnf_n'].to_numpy()).sum())} из {len(m)} строк dev"]
    return []


def c2_full(f: str, fr: dict, f_lnf: np.ndarray, n: int = LD.N_PERM) -> dict:
    """к2 full: n перестановок (блок 22, seed 1…n), цепочка пересчитывается целиком; p по М17 full (решение) и D1 full."""
    t = tabs.tables(fr["key"], {"F": f_lnf}, "full")
    f_sc = {"m17": float(t["m17"]["F"]), "d1": float(t["d1"]["F"])}

    def score(sd: int) -> dict:
        tt = tabs.tables(fr["key"], {"F": CA.chain_lnf(fr, f, sd)}, "full")
        return {"m17": float(tt["m17"]["F"]), "d1": float(tt["d1"]["F"])}

    return PM.c2k(score, f_sc, n) | {"m17_f": f_sc["m17"], "d1_f": f_sc["d1"], "chain": f}


def meta_now(f: str) -> dict:
    return dict(id=pair_ids()[0], code_sha=RG.code_sha(), inputs_sha=inputs_sha(), window="full 2017-2025, шкала О, ключи full цикла 8", status=f"цикл 11А h1, принятая ступень {f}, не выбор (70)", chain=f)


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
    return IO._link(tmp, path)


def read_series(out: Path = T4) -> tuple:
    t = pq.read_table(full_path(out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def dry_run(out: Path = T4) -> tuple:
    f = accepted(out)
    fr = K.frame("full")
    df = build(f, fr)
    if bad := check_dev_part(df, out):
        raise K.SpecMismatch("; ".join(bad))
    return fr, df, f


def calc(path=reestr.REESTR, out: Path = T4, log=print) -> pd.DataFrame:
    accepted(out)
    guard(path, out)                                                            # зарегистрировано до расчёта, sha сходятся, результатов нет
    fr, df, f = dry_run(out)
    c2 = c2_full(f, fr, df["lnf"].to_numpy(float))
    log(f"{write_series(full_path(out), df, meta_now(f))}; {IO.write_c2(c2_path(out), c2 | dict(n_in=int(fr['n_in']), n_rows=len(df)))}")
    t = tabs.tables(fr["key"], {"F": df["lnf"].to_numpy()}, "full")
    fid, cid = pair_ids()
    reestr.record(fid, float(t["d1"]["F"]), path, h=1)
    reestr.record(cid, float(np.mean(c2["d1_perm"])), path, h=1)
    return df


def main(a: list) -> None:
    if len(a) == 1 and a[0] in ("reg", "calc", "--dry-run"):
        if a[0] == "reg":
            print("зарегистрировано:", register())
        elif a[0] == "calc":
            print("full, строк", len(calc()))
        else:
            fr, df, f = dry_run()
            print("dry-run ок, ступень", f, "строк", len(df))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except NotAccepted as e:
        sys.exit(f"ОТКАЗ: {e}")
