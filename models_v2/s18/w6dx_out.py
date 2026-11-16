"""W6_DX: запись и сверка файлов (вынесено из `w6dx` из-за лимита 200 строк). `write` — атомарная, существующий файл — отказ; `file_body` — тело без служебной шапки."""
from __future__ import annotations

import datetime
import hashlib

import pandas as pd


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def header(kind: str, root, code: tuple, inputs: list) -> str:
    h = hashlib.sha256(b"".join((root / p).read_bytes() for p in code)).hexdigest()
    ins = {str(p.relative_to(root)): sha(p) for p in inputs}
    return ("# w6dx-1 · %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, диагностика, на изученной истории, не независимое подтверждение\n# записано %s по часам машины; код sha256 %s (%s)\n"
            "# входы sha256: %s\n" % (kind, datetime.datetime.now().isoformat(timespec="seconds"), h, ", ".join(code), "; ".join("%s=%s" % kv for kv in ins.items())))


def body(df) -> str:
    return df.to_csv(index=False, float_format="%.12g")


def file_body(p) -> str:
    """У CSV пропускаются строки «#», у REPORT.md — строка «<!--» (заголовки Markdown тоже начинаются с «#»)."""
    skip = "<!--" if p.suffix == ".md" else "#"
    return "".join(ln for ln in p.read_text(encoding="utf-8").splitlines(keepends=True) if not ln.startswith(skip))


def same(a, b) -> bool:
    return float("%.12g" % float(a)) == float(b)


def cmp(df, path, keys: tuple, exact: tuple, tol: tuple, what: str) -> None:
    """Сверка строк df с файлом по ключам: `tol` — |Δ| ≤ 1e-9, `exact` — 12 значащих цифр (те же функции, точно)."""
    ref = pd.read_csv(path, comment="#", dtype={"period": str})
    for _, r in df.iterrows():
        f = ref
        for k in keys:
            f = f[f[k] == r[k]]
        if not len(f):
            continue
        f = f.iloc[0]
        bad = [c for c in tol if abs(float(r[c]) - float(f[c])) > 1e-9] + [c for c in exact if not same(r[c], f[c])]
        if bad:
            raise SystemExit("сверка %s: %s против %s: %s — отказ" % (what, r["series"], r["base"], bad))


def write(p, text: str) -> None:
    if p.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % p.name)
    tmp = p.with_name(p.stem + ".tmp" + p.suffix)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    print("записан %s" % p.name)
