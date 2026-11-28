"""T1 цикл 6 (h = 22): запуск. python3 -W ignore -m models_v2.gl3v.t1c6.c6_run --reg | --dev | --full
--reg — регистрация 7 пар dev ДО расчёта (нужна карточка C6_CARD.md); --dev — счёт dev, таблицы, ряды, decision.json;
--full — full выбранного на dev варианта (decision.json); без принятого — отказ. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from . import c6_spec as S, c6_tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "--dev", "--full")
DEC = S.DOCS / "decision.json"


def _note(role: str) -> str:
    return f"role={role};card={S.card_sha()[:8]};seed=20261201;draws=20"


def register_dev() -> int:
    n = 0
    for sfx, role in S.ITEMS.items():
        try:
            reestr.register(S.PFX + sfx, "T1", S.CYCLE, "dev", S.code_sha(), S.card_sha(), note=_note(role), h=S.H)
            n += 1
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise
    return n


def _need_registered(ids: list, scope: str) -> None:
    have = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(S.H) and r["scope"] == scope}
    for i in ids:
        r = have.get(S.PFX + i)
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{S.PFX + i}: не зарегистрирована или код/карточка изменены после регистрации")


def _write(T: dict, alts: dict, window: str) -> None:
    for name, df in T.items():
        (S.DOCS / name).write_text(render.csv_text(df), encoding="utf-8")
    S.OUT.mkdir(parents=True, exist_ok=True)
    for v, df in alts.items():
        df[["date", "ticker", "rv", "tp", "f", "c"]].to_parquet(S.series_path(v, window), index=False)


def _record(rows: pd.DataFrame, dr: pd.DataFrame) -> None:
    done = {r["id"] for r in reestr.read() if r["kind"] == "res" and r["h"] == str(S.H)}
    res = {S.PFX + r["variant"]: r["M17"] for _, r in rows.iterrows()}
    res |= {S.PFX + f"CS-{v}": float(g["M17"].mean()) for v, g in dr.groupby("variant")}
    for i, x in res.items():
        if i not in done:
            reestr.record(i, float(x), h=S.H)


def run_dev() -> int:
    _need_registered(list(S.ITEMS), "dev")
    T, alts, dec = TB.build_dev()
    _write(T, alts, "dev")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False), encoding="utf-8")
    _record(T["dev_variants.csv"], T["dev_draws.csv"])
    print("выбран:", dec["selected"], "| принятые:", dec["accepted"])
    return 0


def run_full() -> int:
    sel = json.loads(DEC.read_text()).get("selected")
    if not sel or sel not in S.ITEMS:
        print("full не считается: ни один вариант не принят на dev")
        return 1
    fid = "F" + sel
    try:
        reestr.register(S.PFX + fid, "T1", S.CYCLE, "full", S.code_sha(), S.card_sha(), note=_note("full"), h=S.H)
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
    _need_registered([fid], "full")
    Tb, alts = TB.build_full(sel)
    _write(Tb, alts, "full")
    print("full:", sel, float(Tb["full_variants.csv"].iloc[0]["M17"]))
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
