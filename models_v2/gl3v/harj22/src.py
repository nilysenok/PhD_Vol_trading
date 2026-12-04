"""Вход: ряд N1 по манифесту FIX_h22.json, сверка sha и М17 (Ц0 карточки; расхождение — стоп, дальше не считать)."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from ..common import evalq, m17
from . import spec


class Stop(Exception):
    """Ц0 не выполнен: sha файла, М17, число строк, бумаг или годов не совпали с манифестом — дальше не считать."""


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version(manifest: dict) -> dict:
    """Версия `UPR8.HJ22.N1` манифеста (ровно одна)."""
    vs = [v for v in manifest["versions"] if v.get("series_id") == spec.SERIES_ID]
    if len(vs) != 1:
        raise Stop(f"в манифесте версий {spec.SERIES_ID}: {len(vs)}, нужна одна")
    return vs[0]


def _frame(path) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=["date", "ticker", "rv", "f"])
    d["date"] = pd.to_datetime(d["date"])
    if (d["date"].dt.year > 2025).any():
        raise Stop("в ряду есть даты прогноза 2026+: не читается")
    return d


def _L(path) -> pd.DataFrame:
    """Кадр потерь окна: date, ticker, rv, year, a (QLIKE, шкала О); строки rv ≤ 0 исключены `evalq.align` (4 строки full)."""
    return evalq.align({"a": _frame(path)})


def load() -> dict:
    """Ц0: sha обоих файлов по манифесту, М17 full и dev из ряда против манифеста (допуск 1e-12 отн.), 17 бумаг, годы 2017–2025."""
    man = json.loads(spec.MANIFEST.read_text(encoding="utf-8"))
    ver = version(man)
    files, shas = {}, {}
    for rel, sha in ver["series"].items():
        got = sha256(spec.ROOT / rel)
        if got != sha:
            raise Stop(f"sha {rel}: {got} ≠ манифест {sha}")
        files["dev" if rel.endswith("_dev.parquet") else "full"], shas[rel] = spec.ROOT / rel, sha
    if set(files) != {"dev", "full"}:
        raise Stop("в манифесте нет пары файлов dev/full")
    full, dev = _L(files["full"]), _L(files["dev"])
    q = float(m17.m17(m17.per_ticker(full, ["a"], spec.YEARS))["a"])
    qd = float(m17.m17(m17.per_ticker(dev, ["a"], spec.DEV_YEARS))["a"])
    for lab, got, want in (("full", q, ver["m17_full_cal"]), ("dev", qd, ver["m17_dev"])):
        if abs(got - float(want)) > spec.TOL_REL * abs(float(want)):
            raise Stop(f"М17 {lab} {got!r} ≠ манифест {want}")
    if full["ticker"].nunique() != m17.N_TICKERS or sorted(full["year"].unique()) != list(spec.YEARS):
        raise Stop("бумаг не 17 или годы не 2017–2025")
    n_dec = int(json.loads(spec.DECISIONS.read_text(encoding="utf-8"))["full"]["n_rows"])
    if len(full) != n_dec:
        raise Stop(f"строк full {len(full)} ≠ {n_dec} (decisions_HJ22.json)")
    return {"full": full, "dev": dev, "m17_full": q, "m17_dev": qd, "shas": shas, "manifest_sha": sha256(spec.MANIFEST), "ver": ver, "files": files}
