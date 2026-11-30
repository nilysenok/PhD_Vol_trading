"""T2S6: показатели устойчивости версии (объявлены в `S6_CARD.md` до счёта; правило (42) не меняют — печатаются и служат вторичным ключом (43) при равной сложности).

Версия (спецификация `cfg` и её КЛ `pick`) считается на R = 10 независимых наборах зёрен (набор r — зёрна 42 + r·n … 42 + r·n + n − 1, n — число зёрен версии), окно dev (строго t⁺ ≤ 31.12.2021):
  u1 — разброс М17 dev по наборам: 100·sd(ddof = 1)/среднее, %;
  u2 — худший год dev: наибольший по годам 2017–2021 М17 года (среднее по наборам) и этот год;
  u3 — хвост бумаг: наибольший QLIKE бумаги dev (среднее по наборам) / М17 dev;
  u4 — сдвиг даты переоценки на 1 месяц назад (все границы t⁺ раньше на месяц): среднее по наборам |М17(сдвиг)/М17 − 1|·100, %.
Ряды в памяти, сохраняется таблица `USTOJ.csv` (по строке на версию). `python3 -W ignore -m models_v2.gl3v.t2s6.ustoj --register|--compute|--check`.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s6 import calc, chain, mem, spec as S

R = 10
SHIFT = 1
PATH = S.DOC / "USTOJ.csv"
COLS = ["id", "n_seeds", "kl", "m17_dev", "u1", "u2", "u2_year", "u3", "u4"]


def seed_sets(n: int) -> list:
    return [tuple(42 + r * n + i for i in range(n)) for r in range(R)]


def indicators(cx, cfg: calc.Cfg, pick: str) -> dict:
    """u1…u4 версии: `pick` — КЛ версии (из решения); без калибровки — KL0."""
    n = len(cfg.seeds)
    m, yrs, tk, sh = [], [], [], []
    for seeds in seed_sets(n):
        L = mem.loss_table(mem.raws(cx, cfg, seeds, mem.DEV), pick)
        Ls = mem.loss_table(mem.raws(cx, replace(cfg, shift=SHIFT), seeds, mem.DEV), pick)
        m.append(mem.m17_of(L, "dev"))
        yrs.append(mem.by_year(L))
        tk.append(mem.by_ticker(L))
        sh.append(mem.m17_of(Ls, "dev"))
    m, sh = np.array(m), np.array(sh)
    ym = {y: float(np.mean([d[y] for d in yrs])) for y in mem.DEV}
    worst = max(ym, key=ym.get)
    return {"n_seeds": n, "kl": pick, "m17_dev": float(m.mean()), "u1": float(100 * m.std(ddof=1) / m.mean()), "u2": ym[worst], "u2_year": worst,
            "u3": float(pd.concat(tk, axis=1).mean(axis=1).max() / m.mean()), "u4": float(np.mean(np.abs(sh / m - 1.0)) * 100)}


def versions() -> dict:
    """id → (спецификация, КЛ): действующая рекомендованная `REC` и принятые кандидаты (по решениям)."""
    C = S.C
    out = {"REC": (S.BASE_CFG, "KL0")}
    for k, d in chain.dec(C).items():
        if d["accepted"]:
            out[k] = (chain.cfg_of(C, k), d["pick"])
    return out


def params_sha() -> str:
    return reg.sha_obj({"R": R, "shift": SHIFT, "versions": {k: [asdict(c), kl] for k, (c, kl) in versions().items()}, "seeds0": 42})


def code_sha() -> str:
    d = Path(__file__).parent
    return reg.sha_obj([reg.sha_files([d / n for n in ("ustoj.py", "mem.py", "calc.py", "cal.py")]), S.C.engine_sha()])


def register() -> int:
    i = f"{S.PREFIX}.U"
    if i in reg.have(S.H):
        return 0
    reestr.register(i, S.TEAM, S.CYCLE, "dev", code_sha(), params_sha(), f"показатели устойчивости u1…u4 версий {sorted(versions())}; R = {R} наборов зёрен, сдвиг {SHIFT} мес.", h=S.H)
    return 1


def compute() -> None:
    reg.registered(S.PREFIX, "U", S.H, params_sha(), code_sha())
    if PATH.exists():
        raise SystemExit(f"{PATH.name} уже записан, перезапись запрещена — ничего не записано")
    cx = calc.make_ctx(S.H)
    rows = [{"id": k, **indicators(cx, c, kl)} for k, (c, kl) in versions().items()]
    pd.DataFrame(rows)[COLS].to_csv(PATH, index=False)
    print(f"записан {PATH.name}: версий {len(rows)}")


def table() -> pd.DataFrame:
    return pd.read_csv(PATH).set_index("id")


def check() -> int:
    """Сверка: файл есть, версии = принятые + REC, sha ключа реестра совпал с текущим; ничего не пишет."""
    t = table() if PATH.exists() else None
    rr = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == f"{S.PREFIX}.U"]
    ok = t is not None and set(t.index) == set(versions()) and bool(rr) and rr[0]["params_sha"] == params_sha()
    print(f"{PATH.name}:", "версии и ключ реестра совпали" if ok else "РАСХОДИТСЯ")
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
