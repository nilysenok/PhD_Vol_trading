"""T2S7: показатели устойчивости версий — СПРАВКА, не критерий (объявлено в `S7_CARD.md` до счёта; решение A1–A7 они не меняют).

u1…u4 — как в `t2s6.ustoj` (R = 10 независимых наборов зёрен на версию, окно dev, строго t⁺ ≤ 31.12.2021): u1 разброс М17 dev по наборам, %; u2 худший год dev; u3 хвост бумаг; u4 сдвиг переоценки на 1 мес. назад.
Версии: `Kc1` (действующая рекомендованная, одно зерно), `Kc3` (база, три зерна) и оба кандидата (КЛ — из решения). Бутстрап «доля выборок с М17 full ≥ 1,100» (стационарный блочный по датам, B = 2000, seed 2811,
`t2s6.dx.boot_m17`) — только для базы и принятых кандидатов (full — только принятым). Таблицы `USTOJ.csv`, `BOOT.csv` в каталоге листа пишутся один раз.
`python3 -W ignore -m models_v2.gl3v.t2s7.ustoj --register|--compute|--check`.
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t2s6 import calc, dx, mem, ustoj as u6
from models_v2.gl3v.t2s7 import dec, spec as S

PATH, BOOT = S.DOC / "USTOJ.csv", S.DOC / "BOOT.csv"
COLS = ["id", "n_seeds", "kl", "m17_dev", "u1", "u2", "u2_year", "u3", "u4"]
BCOLS = ["id", "m17_full", "p_ge_goal", "p5", "p50", "p95"]


def versions() -> dict:
    """id → (спецификация, КЛ): `Kc1`, `Kc3` и все решённые кандидаты (КЛ — из решения; принятость — в таблицах отчёта)."""
    out, d = {"Kc1": (S.REC_CFG, "KL0"), "Kc3": (S.BASE_CFG, "KL0")}, dec.dec(S.C)
    out.update({k: (S.C.cfg_of(k), d[k]["pick"]) for k in S.C.cand if k in d})
    return out


def boot_ids() -> list:
    """Версии с бутстрапом на full: база и принятые кандидаты."""
    d = dec.dec(S.C)
    return ["Kc3"] + [k for k in S.C.cand if k in d and d[k]["accepted"]]


def params_sha() -> str:
    return reg.sha_obj({"R": u6.R, "shift": u6.SHIFT, "versions": {k: [asdict(c), kl] for k, (c, kl) in versions().items()}, "boot": boot_ids(), "B": dx.B_BOOT, "goal": S.GOAL, "seeds0": 42})


def code_sha() -> str:
    d, s6 = Path(__file__).parent, Path(dx.__file__).parent
    return reg.sha_obj([reg.sha_files([d / "ustoj.py", s6 / "ustoj.py", s6 / "mem.py", s6 / "calc.py", s6 / "cal.py", s6 / "dx.py"]), S.C.engine_sha()])


def register() -> int:
    i = f"{S.PREFIX}.U"
    if i in reg.have(S.H):
        return 0
    if len(versions()) < 2 + len(S.C.cand):
        raise SystemExit("показатели устойчивости регистрируются после решений по всем кандидатам — ничего не записано")
    reestr.register(i, S.TEAM, S.CYCLE, "full", code_sha(), params_sha(), f"показатели устойчивости (справка) версий {sorted(versions())}; R = {u6.R} наборов зёрен; бутстрап full для {boot_ids()}", h=S.H)
    return 1


def boot_row(k: str) -> dict:
    """Бутстрап М17 full базы (`Kc3`, ряды `T2S4.D3`) или принятого кандидата."""
    C = S.C
    raw, fin = (lad.base_raw(C, "full"), lad.base_fin(C, "full")) if k == "Kc3" else (dec.raw_of(C, k, "full"), dec.fin_of(C, k, "full"))
    L = evalu.pair_L(raw, fin)
    m = dx.boot_m17(L)
    return {"id": k, "m17_full": mem.m17_of(L, "full"), "p_ge_goal": float((m >= S.GOAL).mean()), **{f"p{q}": float(np.percentile(m, q)) for q in (5, 50, 95)}}


def compute() -> None:
    C = S.C
    reg.registered(S.PREFIX, "U", S.H, params_sha(), code_sha())
    ex = [p.name for p in (PATH, BOOT) if p.exists()]
    if ex:
        raise SystemExit(f"{ex} уже записаны, перезапись запрещена — ничего не записано")
    cx = calc.make_ctx(S.H)
    rows = [{"id": k, **u6.indicators(cx, c, kl)} for k, (c, kl) in versions().items()]
    brows = [boot_row(k) for k in boot_ids()]
    pd.DataFrame(rows)[COLS].to_csv(PATH, index=False)
    pd.DataFrame(brows)[BCOLS].to_csv(BOOT, index=False)
    print(f"записаны {PATH.name} (версий {len(rows)}) и {BOOT.name} (версий {len(brows)}); цель {C.goal}")


def table() -> pd.DataFrame:
    return pd.read_csv(PATH).set_index("id")


def boot_table() -> pd.DataFrame:
    return pd.read_csv(BOOT).set_index("id")


def check() -> int:
    """Сверка: файлы есть, версии совпали, ключ реестра совпал с текущим; ничего не пишет."""
    rr = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == f"{S.PREFIX}.U"]
    ok = PATH.exists() and BOOT.exists() and set(table().index) == set(versions()) and set(boot_table().index) == set(boot_ids()) and bool(rr) and rr[0]["params_sha"] == params_sha()
    print(f"{PATH.name}, {BOOT.name}:", "версии и ключ реестра совпали" if ok else "РАСХОДИТСЯ")
    return 0 if ok else 1


def main(a: list) -> int:
    if a == ["--register"]:
        print("новых строк:", register())
        return 0
    if a == ["--compute"]:
        compute()
        return 0
    if a == ["--check"]:
        return check()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
