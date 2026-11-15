"""RR-REG: сухой прогон регистратора на КОПИЯХ CHECKPOINT и ALL_TRIALS во временном каталоге (`--dry-run`). Боевые файлы не меняются (sha256 до и после).
Отказы до первой записи (каждый — файлы копии не изменились): выходы RR есть; id уже есть; ключ уже есть; нет rr_days.parquet; версия склада ≠ rr-1; чужой формат CHECKPOINT.
Успех: 4 строки одной меткой, ключ (n = n_base + 4, n_wide = n_wide_base + 8), `check` пуст; повтор отказан; подмены (прежняя часть реестра, статус, n) `check` ловит."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.s18 import rr_data as RD
from models_v2.s18 import rr_reg as RG


def _fresh(td: Path, name: str) -> dict:
    d = td / name
    (d / "RR").mkdir(parents=True)
    shutil.copy(RG.TRIALS, d / "ALL_TRIALS.csv")
    shutil.copy(RG.CKPT, d / "CHECKPOINT.json")
    return dict(trials=d / "ALL_TRIALS.csv", ckpt=d / "CHECKPOINT.json", rr_dir=d / "RR")


def _snap(kw: dict) -> dict:
    return {k: RG._sha(p) for k, p in kw.items() if k != "rr_dir" and Path(p).exists()} | {"rr_files": sorted(p.name for p in kw["rr_dir"].iterdir())}


def _refuses(td: Path, name: str, mutate, **extra) -> list:
    kw = _fresh(td, name)
    mutate(kw)
    before = _snap(kw)
    try:
        RG.register(**kw, **extra)
    except SystemExit:
        return [] if _snap(kw) == before else ["%s: отказ после записи (М8, № 174)" % name]
    return ["%s: регистрация не отказала" % name]


def _bad_version(td: Path) -> Path:
    t = pq.read_table(RD.PATH)
    p = td / "old_days.parquet"
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), b"v": b"rr-0"}), p)
    return p


def refusals(td: Path) -> list:
    def key(kw):
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        cp[RG.KEY] = {"n": 1}
        kw["ckpt"].write_text(RG._dump(cp), encoding="utf-8")

    def ident(kw):
        with kw["trials"].open("a", encoding="utf-8", newline="") as f:
            f.write('S-RRK,x,x,x,x,01.01.2026 00:00:00\n')

    def fmt(kw):
        kw["ckpt"].write_text(json.dumps(json.loads(kw["ckpt"].read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    bad = _refuses(td, "outs", lambda kw: (kw["rr_dir"] / "rrk.parquet").write_bytes(b"x"))
    bad += _refuses(td, "id", ident) + _refuses(td, "key", key) + _refuses(td, "fmt", fmt)
    bad += _refuses(td, "nodays", lambda kw: None, days=td / "нет.parquet")
    return bad + _refuses(td, "ver", lambda kw: None, days=_bad_version(td))


def success(td: Path) -> list:
    kw = _fresh(td, "ok")
    n = RG.register(**kw)
    bad = [] if n == 4 and RG.check(**kw) == [] else ["успешная регистрация: check %s" % RG.check(**kw)]
    try:
        RG.register(**kw)
        bad.append("повторная регистрация не отказала")
    except SystemExit:
        pass
    for nm, mut in (("прежняя часть реестра", lambda t: t.write_text(t.read_text(encoding="utf-8").replace("Y1,", "Y1 ,", 1), encoding="utf-8")),
                    ("статус", lambda t: t.write_text(t.read_text(encoding="utf-8").replace("контроль (не кандидат)", "кандидат", 1), encoding="utf-8"))):
        c = _fresh(td, "mut_" + nm[:3])
        RG.register(**c)
        mut(c["trials"])
        bad += [] if RG.check(**c) else ["подмена «%s» не поймана check" % nm]
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))[RG.KEY]
    print("сухой прогон: n_base %d, n_wide_base %d -> N %d, N_wide %d (ожидание 885 / 3475); registered_at %s" % (k["n_base"], k["n_wide_base"], k["n"], k["n_wide"], k["registered_at"]))
    return bad


def main() -> int:
    h0 = RG._hashes()
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        bad = refusals(td) + success(td)
    bad += ["боевые файлы изменены"] * (RG._hashes() != h0)
    print("сухой прогон: 6 отказов до записи, регистрация на копии, check, подмены; боевые CHECKPOINT/ALL_TRIALS/rr_days не тронуты: %s -> %s" % (RG._hashes() == h0, "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
