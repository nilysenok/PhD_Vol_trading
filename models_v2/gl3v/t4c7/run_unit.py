"""Р5-C7R, K7-11: единица h цикла 7 на dev (шкала О) — проходы лестницы, правило принятия (ARH7 6.2), ворота, к2, абляции. Решающий показатель — М17 dev, D1 рядом.

`compute` счёта не запускает сам: вызывается из `run.run_unit` после ворот «регистрация до счёта». Все проходы — `walk.walk` с `RSpec(embargo=h)` явно (класс № 99).
Проходы (по h): ANC, LIN, LINk, GBM, GBMp (h22 — без GBM, GBMp) и диагностические D1H, GBM.nr, LIN.cp. Правило принятия — первая из `ladder.CHAIN[h]` ступень, прошедшая R1 (а)–(е)
(`t4c2/rule.r1`, p = 0,10) против входа слота F⁰ с контролями `ladder.RULES[..]["better"]` (ANC — (а)–(д)); контроль, побитно равный ступени, отличной от F⁰, ступень не пропускает (№ 218 (е)).
Ворота замены (h1, h22): принятая ступень против B0 — R1 (а)–(д); h5 — ворот нет (B0 = ядро). F = ступень, если приняты и она, и ворота; иначе F ≡ B0 (резерв), ступень — справочно (`F_c7`).
к2 и абляции — только для принятого F вида LIN / GBM. Таблица 2×2: F_K с КЛ0 | F⁰ = c_K·F_K | F_raw = F_K·A | F = c_K·F_K·A (П4); Λ(F) = F.
Кэш проходов (`T4C7H<h>.work/`) — для возобновления: имя файла содержит `code_sha` пакета; чужой sha — пересчёт."""
from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import final as FN, rule as R
from models_v2.gl3v.t4c7 import ladder as LD, perm as PM, run_in as RI, walk as W

KINDS = ("anc", "lin", "gbm")


class Work:
    """Кэш проходов: ключ -> (ln F, строки снимков). Запись атомарная (tmp + rename)."""

    def __init__(self, h: int, sha: str):
        self.dir, self.sha = RI.OUT / f"T4C7H{h}.work", sha[:12]
        self.dir.mkdir(exist_ok=True)

    def get(self, key: str, fn):
        p = self.dir / (hashlib.sha256(key.encode()).hexdigest()[:16] + f".{self.sha}.pkl")
        if p.exists():
            return pickle.load(open(p, "rb"))
        out = fn()
        pickle.dump(out, open(str(p) + ".tmp", "wb"))
        os.replace(str(p) + ".tmp", p)
        return out


def run_ids(h: int) -> list:
    """id проходов: ядро лестницы (кроме B0) и диагностические виды (D1H, GBM.nr, LIN.cp)."""
    core = [i for i in LD.RUNS if i != "B0" and i in LD.IDS[h]]
    return core + [i for i in LD.IDS[h] if LD.role_of(i) == "diag" and (LD.recipe(h, i) or {}).get("kind") in KINDS]


def lnf(ctx: dict, key: str, name: str, rec: dict, seed=None, work=None) -> tuple:
    """(ln F прохода, строки снимков `RFit`); ln F = ln F⁰ + ln A."""
    def go():
        rows, tree, var = PM.prepare(ctx["rows"], ctx["h"], name, rec, seed)
        a, snaps = W.walk(rows, var, W.RSpec(embargo=ctx["h"]), tree)
        return ctx["f0"] + a, [s.row() for s in snaps]
    return work.get(key, go) if work else go()


def r1_row(ctx: dict, name: str, role: str, ser: dict, ctls: list, strict: bool) -> dict:
    pre, h = ctx["f0"], ctx["h"]
    x = R.r1(ctx["key"], h, pre, ser[name], pre, ser[name], {c: ser[c] for c in ctls}, strict)
    x.update(slot="S1", name=name, role=role, h=h, scale="O", accepted=False, reason=R.reasons(x))
    x["ctl_identical"] = [c for c in ctls if np.array_equal(ser[c], ser[name]) and not np.array_equal(ser[name], pre)]
    if x["ctl_identical"]:
        x["pass"] = False
    return x


def ladder(ctx: dict, ser: dict, strict: bool = True) -> tuple:
    """-> (строки R1, принятая ступень или None): ступени в порядке `CHAIN`, затем контроли LINk, GBMp (R1 против F⁰ без контролей, справочно)."""
    h = ctx["h"]
    rows = [r1_row(ctx, nm, "step", ser, list(LD.RULES[nm]["better"]), strict) for nm in LD.CHAIN[h]]
    rows += [r1_row(ctx, c, "control", ser, [], strict) for c in ("LINk", "GBMp") if c in ser]
    acc = next((r["name"] for r in rows if r["role"] == "step" and r["pass"]), None)
    for r in rows:
        r["accepted"] = r["name"] == acc
    return rows, acc


def gate(ctx: dict, ser: dict, acc: str | None, strict: bool = True) -> dict | None:
    """Ворота замены: R1 (а)–(д) принятой ступени против B0 (h1, h22); h5 — нет ворот. Нет ступени — None."""
    if acc is None:
        return None
    if LD.GATE[ctx["h"]] is None:
        return dict(applicable=False, **{"pass": True}, reason="нет ворот: B0 = ядро, ворота совпадают с S1")
    b0, h = ctx["b0"], ctx["h"]
    x = R.r1(ctx["key"], h, b0, ser[acc], b0, ser[acc], {}, strict)
    return dict(x, applicable=True, reason=R.reasons(x), name=acc)


def sc_of(ctx: dict, lf, strict: bool = True) -> dict:
    return FN.scores(ctx["key"], lf, strict)


def extras(ctx: dict, acc: str, ser: dict, f_score: dict, work, strict: bool) -> tuple:
    """к2 (19 перестановок) и абляции принятого F; ANC — нет (нет блоков x): к2 не определён, абляции — только ℓ не имеют смысла."""
    h, rec = ctx["h"], LD.recipe(ctx["h"], acc)
    if rec["kind"] == "anc":
        return None, []
    prec = PM.perm_recipe(h, rec)
    c2 = PM.c2k(lambda sd: sc_of(ctx, lnf(ctx, f"C2k.s{sd}.{acc}", "C2k", prec, sd, work)[0], strict), f_score)
    abl = []
    for i in LD.IDS[h]:
        if not i.startswith("F.abl_"):
            continue
        drop = i[len("F.abl_"):]
        s = sc_of(ctx, lnf(ctx, f"{i}.{acc}", i, PM.abl_recipe(rec, drop), None, work)[0], strict)
        abl.append(dict(id=i, dropped=drop, m17=s["m17"], d1=s["d1"], delta_pct=100 * (s["m17"] / f_score["m17"] - 1), delta_pct_d1=100 * (s["d1"] / f_score["d1"] - 1)))
    return c2, abl


def grid(ctx: dict, acc: str | None, lf_acc, strict: bool) -> list:
    """Таблица 2×2 по принятой ступени (даже если ворота не пройдены): ячейки B (F_K, КЛ0), Λ(B) = F⁰, F_raw = F_K·A, F = F⁰·A. Нет ступени — пусто."""
    if acc is None:
        return []
    lk, fr = ctx["f0"], ctx["fr"]
    fk, a = lk - fr["lc"].to_numpy(float), lf_acc - lk
    cells = {"B (F_K, КЛ0)": fk, "Λ(B) = F⁰ = c_K·F_K": lk, "F_raw = F_K·A": fk + a, "F = c_K·F_K·A": lf_acc}
    return [dict(cell=c, **sc_of(ctx, v, strict)) for c, v in cells.items()]


def compute(ctx: dict, work: Work | None = None, strict: bool = True, with_extras: bool = True) -> dict:
    h = ctx["h"]
    ser, snaps = {"B0": ctx["b0"], "C1k": ctx["c1k"], "F0": ctx["f0"]}, {}
    for i in run_ids(h):
        ser[i], snaps[i] = lnf(ctx, i, i, LD.recipe(h, i), None, work)
    rows, acc = ladder(ctx, ser, strict)
    g = gate(ctx, ser, acc, strict)
    final = acc is not None and g["pass"]
    ser["F_c7"] = ser[acc] if acc else ctx["b0"]
    ser["F"] = ser[acc] if final else ctx["b0"]
    sc = {k: sc_of(ctx, v, strict) for k, v in ser.items()}
    c2, abl = extras(ctx, acc, ser, sc["F"], work, strict) if (final and with_extras) else (None, [])
    return dict(h=h, scale="O", b0="B0", chain=[acc] if acc else [], accepted=bool(final), gate=g, rows=rows, series=ser, scores=sc, f_score=sc["F"], c2=c2, abl=abl,
                diag=[i for i in run_ids(h) if LD.role_of(i) == "diag"], rfit={k: pd.DataFrame(v) for k, v in snaps.items()}, grid=grid(ctx, acc, ser["F_c7"], strict),
                n_rows=len(ctx["key"]), key=pd.DataFrame(ctx["key"][["date", "ticker", "y", "tp"]]).copy(),
                power={i: LD.power_of(h, i) for i in LD.IDS[h] if LD.power_of(h, i)})


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; условные (не посчитанные) отсутствуют; G — диагностика без числа."""
    sc = u["scores"]
    out = {i: sc[i]["d1"] for i in LD.IDS[u["h"]] if i in sc}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    out.update({a["id"]: a["d1"] for a in u["abl"]})
    return out
