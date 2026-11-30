"""Р8b-K3-0 (Ж-324 п. 3): регистрация, сторож дат, замыкание кода, ключ регистрации `K3_RUN.json`.

Исследовательское сравнение MON и HS22′ (h22). На роль выпуска не претендуют (Ж-324 п. 2, (70)). Карточка — `docs/otchety/gl3v/T4/K3/K3_CARD.md`.
Три пары реестра (h22): `T4K3H22.G` (dev, Г-пара: контроли «тот же уровень», посчитанные архитектором до регистрации), `T4K3.MON.full`, `T4K3.HS22p.full` (гипотезы H-K3.1, H-K3.2 — в note).
N программы на дату регистрации читается из ключа `K3_RUN.json`, а не из живого реестра (класс № 178/215). Регистрация — до счёта; повтор и дубль — отказ до записи.

python3 -W ignore -m models_v2.gl3v.t4k3.reg --register | --check     (неизвестный флаг — rc 2 без записи)
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr

ROOT = reestr.ROOT
T3, T4 = ROOT / "data/regen/gl3v/T3", ROOT / "data/regen/gl3v/T4"
DOC = ROOT / "docs/otchety/gl3v/T4/K3"
CARD, RUN = DOC / "K3_CARD.md", DOC / "K3_RUN.json"
DIAG = DOC / "diag"
LOCK = pd.Timestamp("2026-03-02")
DEV_END = pd.Timestamp("2021-12-31")
SEEDS = (42, 43, 44)
H, ALPHA, M_FAMILY = 22, 0.10, 2
MON, HSP, G = "T4K3.MON.full", "T4K3.HS22p.full", "T4K3H22.G"
IDS = (G, MON, HSP)
N_ROWS = {"full": 39488, "dev": 21097, "w2022": 18391}
SIGN = ("MON и HS22′ — строки исследовательского сравнения (Ж-324 п. 3). На роль выпуска не претендуют, пока не пройдут предрегистрированное правило; "
        "решения по full не принимаются (70), база не заменяется (Ж-324 п. 2).")
HYP = {"H-K3.1": "М17 MON < М17 F3", "H-K3.2": "М17 HS22′ < М17 HS22"}
HYP_TXT = ("окно 2022–2025 (t⁺ ≥ 2022-01-01, ключ C9 full, 18 391 строк); DM STAT_CARD h = 22, односторонний «ряд лучше», α = 0,10; Холм внутри K3 m = 2; "
           "предрегистрированная исследовательская проверка, окно просмотрено для других моделей, на выпуск и базу не влияет")
TEAM, CYCLE = "T4", "K3"


class Refusal(SystemExit):
    """Отказ до любой записи."""


def mon_file(seed: int, out: Path = T4) -> Path:
    return out / f"T4K3.MON.full.h22.s{seed}.parquet"


def mon_meta(seed: int, out: Path = T4) -> Path:
    return out / f"T4K3.MON.full.h22.s{seed}.json"


def hsp_file(out: Path = T4) -> Path:
    return out / "T4K3.HS22p.full.h22.parquet"


def g_file(out: Path = T4) -> Path:
    return out / "T4K3H22.G.dev_h22.parquet"


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def read_guarded(path, columns=None) -> pd.DataFrame:
    """Сторож дат (M3): сначала читаются ТОЛЬКО столбцы date и tp; строка с d или t⁺ ≥ 2026-03-02 — отказ до чтения остальных столбцов (в т. ч. y)."""
    names = pq.read_schema(path).names
    dt = [c for c in ("date", "tp") if c in names]
    head = pd.read_parquet(path, columns=dt)
    for c in dt:
        if len(head) and pd.to_datetime(head[c]).max() >= LOCK:
            raise Refusal(f"сторож: {Path(path).name}: {c} ≥ {LOCK.date()} — данные не читаются")
    df = pd.read_parquet(path, columns=columns)
    for c in ("date", "tp"):
        if c in df:
            df[c] = pd.to_datetime(df[c])
    return df


def guard_frame(df: pd.DataFrame, name: str) -> None:
    for c in ("date", "tp"):
        if c in df and len(df) and pd.to_datetime(df[c]).max() >= LOCK:
            raise Refusal(f"сторож: {name}: {c} ≥ {LOCK.date()}")


# ---- замыкание кода (M10): по импортам внутри models_v2/gl3v, а не по каталогу

def _imports(path: Path) -> set:
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("models_v2.gl3v"):
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names if a.name.startswith("models_v2.gl3v")}
    return out


def _file(mod: str, root: Path) -> Path | None:
    p = root / (mod.replace(".", "/") + ".py")
    return p if p.exists() else None


def closure(entries=("mon_full", "frame"), root: Path = ROOT, pkg: str = "models_v2.gl3v.t4k3") -> list:
    """Файлы замыкания импортов от входных модулей (по возрастанию пути)."""
    todo, seen = [f"{pkg}.{m}" for m in entries], {}
    while todo:
        m = todo.pop()
        f = _file(m, root)
        if f is None or f in seen:
            continue
        seen[f] = m
        todo += sorted(_imports(f))
    return sorted(seen)


def code_sha(entries=("mon_full", "frame"), root: Path = ROOT, pkg: str = "models_v2.gl3v.t4k3") -> str:
    h = hashlib.sha256()
    for p in closure(entries, root, pkg):
        h.update(f"{p.relative_to(root)}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


# ---- входы и ключи

def input_files(t3: Path = T3, t4: Path = T4) -> list:
    return ([t3 / f"T3c11.M22.h22.s{s}.parquet" for s in SEEDS] + [t3 / "T3c3.F3.full.h22.s0.parquet", t4 / "T4C9H22.F.full_h22.parquet", t4 / "T4C8H22.F.full_h22.parquet"]
            + [ROOT / "models_v2/gl3v/t3c11/fit.py", DIAG / "k3_common.py", DIAG / "out/k3_cmp.txt"])


def inputs_sha(files=None) -> dict:
    return {Path(p).name: sha_file(p) for p in (input_files() if files is None else files)}


def params_sha(i: str, card: Path = CARD) -> str:
    from models_v2.gl3v.t3 import keys
    from models_v2.gl3v.t3c11 import fit, spec as S
    base = {"id": i, "card": sha_file(card), "sign": SIGN, "hyp": HYP_TXT}
    if i == MON:
        return sha_obj(base | {"cfg": S.cfg_of("M22").__dict__, "spec": fit.spec_of(22, "full"), "scope": "full", "years": S.SCOPES["full"], "seeds": SEEDS,
                               "formula": "ln f_MON = mean_s ln f_s", "data": keys.data_sha(), "H-K3.1": HYP["H-K3.1"]})
    if i == HSP:
        return sha_obj(base | {"formula": "ln F = 2/3*(1/2 ln X + 1/2 ln MON) + 1/3 ln P5", "inputs": inputs_sha(), "H-K3.2": HYP["H-K3.2"]})
    return sha_obj(base | {"formula": "mbar = mean(ln MON - ln F3) по 252 прошлым строкам бумаги (даты < d); F3L = F3 + mbar; HS22L = HS22 + mbar/3", "window": 252,
                           "script": sha_file(DIAG / "k3_common.py"), "scope": "dev"})


def notes(i: str) -> str:
    if i == G:
        return ("Г-пара K3: контроли «тот же уровень» F3L, HS22L на dev посчитаны архитектором ДО регистрации (диагностика Р8-K3, `T4/K3/diag/k3_common.py`, `k3_cmp.py`) — просмотр; "
                "ряд пересчитан этим листом по тому же правилу. Только dev, на выпуск не влияет")
    h = "H-K3.1" if i == MON else "H-K3.2"
    return f"{h}: {HYP[h]}; {HYP_TXT}. Исследовательская строка K3-0, не выбор (70)"


class Reg:
    """Ключ регистрации (RUN) и его проверки; пути подменяются тестами."""

    def __init__(self, path: Path = reestr.REESTR, run: Path = RUN):
        self.path, self.run = Path(path), Path(run)

    def rows(self) -> dict:
        return {r["id"]: r for r in reestr.read(self.path) if r["kind"] == "reg" and r["h"] == str(H) and r["id"] in IDS}

    def load(self) -> dict:
        if not self.run.exists():
            raise Refusal(f"{self.run.name}: ключа регистрации нет — расчёт и запись отказаны")
        return json.loads(self.run.read_text(encoding="utf-8"))

    def registered(self, i: str, code_entries=("mon_full", "frame")) -> dict:
        """Расчёт ряда i разрешён только при зарегистрированной паре с ключом RUN и тем же кодом (M8); иначе отказ до записи."""
        rec, row = self.load(), self.rows().get(i)
        if row is None or rec["rows"].get(i, {}).get("params_sha") != row["params_sha"] or rec["code_sha"] != row["code_sha"]:
            raise Refusal(f"{i}: не зарегистрирован или ключ не совпал — расчёт не начат")
        if rec["code_sha"] != code_sha(code_entries):
            raise Refusal(f"{i}: код изменён после регистрации (замыкание) — расчёт не начат")
        return rec

    def register(self, params=None, code=None, now=None) -> dict:
        """Три пары реестра и ключ RUN. Дубль любой пары или готовый RUN — отказ до записи чего-либо."""
        have = self.rows()
        if have or self.run.exists():
            raise Refusal(f"регистрация уже есть ({sorted(have)}) или {self.run.name} существует — отказ, ничего не записано")
        missing = [str(p) for p in input_files() if not Path(p).exists()]
        if missing:
            raise Refusal(f"нет входов: {missing[:3]}")
        for p in input_files()[:6]:
            read_guarded(p, columns=["date"] + (["tp"] if "tp" in pq.read_schema(p).names else []))
        code = code or code_sha()
        params = params or {i: params_sha(i) for i in IDS}
        t = (now or datetime.now()).isoformat(timespec="seconds")
        for i in IDS:
            reestr.register(i, TEAM, CYCLE, "dev" if i == G else "full", code, params[i], notes(i), self.path, h=H)
        n_prog = len({(r["id"], r["h"]) for r in reestr.read(self.path) if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()
        rec = {"time": t, "code_sha": code, "card_sha": sha_file(CARD), "inputs_sha": inputs_sha(), "n_program": n_prog, "n_own": len(IDS), "alpha": ALPHA, "m_family": M_FAMILY,
               "rows": {i: {"params_sha": params[i], "scope": "dev" if i == G else "full"} for i in IDS}, "hypotheses": {k: {"text": v, "window": HYP_TXT} for k, v in HYP.items()}, "sign": SIGN}
        tmp = self.run.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.run)
        return rec

    def check(self) -> list:
        """Только чтение: три пары есть, регистрация раньше любого ряда, ключи и входы совпали."""
        bad = []
        try:
            rec, rows = self.load(), self.rows()
        except Refusal as e:
            return [str(e)]
        for i in IDS:
            if i not in rows:
                bad.append(f"{i}: нет в реестре")
            elif rows[i]["params_sha"] != rec["rows"][i]["params_sha"] or rows[i]["code_sha"] != rec["code_sha"]:
                bad.append(f"{i}: ключ реестра ≠ RUN")
        if rec["card_sha"] != sha_file(CARD):
            bad.append("карточка изменена после регистрации")
        now = inputs_sha()
        bad += [f"вход {k}: sha изменился" for k, v in rec["inputs_sha"].items() if now.get(k) != v]
        reg_t = min((r["time"] for r in rows.values()), default="9")
        for p in [mon_file(s) for s in SEEDS] + [hsp_file(), g_file()]:
            if p.exists() and datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") < reg_t:
                bad.append(f"{p.name}: записан раньше регистрации")
        return bad


def main(a: list) -> int:
    r = Reg()
    if a == ["--register"]:
        rec = r.register()
        print("зарегистрировано:", ", ".join(IDS), "| N программы на дату регистрации:", rec["n_program"])
        return 0
    if a == ["--check"]:
        bad = r.check()
        print("регистрация K3-0:", "ок" if not bad else bad)
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
