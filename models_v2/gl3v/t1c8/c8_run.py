"""T1 цикл 8 (h = 22): запуск. python3 -W ignore -m models_v2.gl3v.t1c8.c8_run --reg | --dev | --full
--reg — регистрация 13 пар dev ДО расчёта (нужна карточка C8_CARD.md); --dev — счёт dev, таблицы, ряды, decision.json;
--full — full принятых на dev вариантов (decision.json), регистрация непосредственно перед счётом; без принятых — отказ ДО регистрации.
Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from . import c8_spec as S, c8_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "--dev", "--full")
DEC = S.DOCS / "decision.json"
REG_PATH = reestr.REESTR  # тесты подменяют путь (изоляция боевого реестра)


def _note(role: str) -> str:
    return f"role={role};card={S.card_sha()[:8]};seed={S.SEED};draws={S.N_DRAWS}"


def _register(i: str, scope: str, role: str) -> bool:
    try:
        reestr.register(S.PFX + i, "T1", S.CYCLE, scope, S.code_sha(), S.card_sha(), note=_note(role), path=REG_PATH, h=S.H)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def register_dev() -> int:
    return sum(_register(i, "dev", role) for i, role in S.ITEMS.items())


def _need_registered(ids: list, scope: str) -> None:
    have = {r["id"]: r for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["h"] == str(S.H) and r["scope"] == scope}
    for i in ids:
        r = have.get(S.PFX + i)
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{S.PFX + i}: не зарегистрирована или код/карточка изменены после регистрации")


def _write(T: dict, alts: dict, window: str) -> None:
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for name, df in T.items():
        (S.DOCS / name).write_text(render.csv_text(df), encoding="utf-8")
    S.OUT.mkdir(parents=True, exist_ok=True)
    for v, df in alts.items():
        df[[c for c in ("date", "ticker", "rv", "tp", "f", "c") if c in df.columns]].to_parquet(S.series_path(v, window), index=False)


def _record(rows: pd.DataFrame, dr: pd.DataFrame) -> None:
    done = {r["id"] for r in reestr.read(REG_PATH) if r["kind"] == "res" and r["h"] == str(S.H)}
    res = {S.PFX + r["variant"]: r["M17"] for _, r in rows.iterrows()}
    res |= {S.PFX + f"CU-{v}": float(g["M17"].mean()) for v, g in dr.groupby("variant")}
    for i, x in res.items():
        if i not in done:
            reestr.record(i, float(x), path=REG_PATH, h=S.H)


def run_dev() -> int:
    _need_registered(list(S.ITEMS), "dev")
    T, alts, dec = TB.build_dev()
    _write(T, alts, "dev")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False), encoding="utf-8")
    _record(T["dev_variants.csv"], T["dev_draws.csv"])
    print("выбран:", dec["selected"], "| принятые:", dec["accepted"])
    return 0


def accepted_variants() -> list:
    """Принятые на dev варианты из decision.json (только имена вариантов цикла, не контролей)."""
    acc = json.loads(DEC.read_text()).get("accepted") if DEC.exists() else None
    return [v for v in S.VARIANTS if v in (acc or [])]


def run_full() -> int:
    sels = accepted_variants()
    if not sels:
        print("full не считается: ни один вариант не принят на dev")
        return 1
    ids = ["F" + v for v in sels]
    for i in ids:
        _register(i, "full", "full")
    _need_registered(ids, "full")
    T, alts = TB.build_full(sels)
    _write(T, alts, "full")
    v = T["full_variants.csv"]
    for s in sels:
        m = float(v[v["variant"] == s].iloc[0]["M17"])
        reestr.record(S.PFX + "F" + s, m, path=REG_PATH, h=S.H)
        print("full:", s, m)
    return 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    if argv[0] == "--reg":
        print("зарегистрировано новых пар:", register_dev())
        return 0
    return run_dev() if argv[0] == "--dev" else run_full()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
