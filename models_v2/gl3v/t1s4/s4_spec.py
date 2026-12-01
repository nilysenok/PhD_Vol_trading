"""T1S4 (лист Р5-HJS4): простая HAR-J со скачками, h = 1, 5 (карточка `T1/S4/S4_CARD.md`): спецификации, идентификаторы, sha, спецификации ролей FIX (тест ролей)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace

from models_v2.gl3v.t1s2 import s2_spec as S2
from models_v2.gl3v.t1s3 import s3_spec as S3

ROOT, G, OUT = S3.ROOT, S3.G, S3.OUT
DOCS = ROOT / "docs/otchety/gl3v/T1/S4"
CARD = DOCS / "S4_CARD.md"
PFX, CYCLE, HS = "T1-S4-", "S4", (1, 5)
GOALS, EXACT, COMMON = S3.S0.GOALS, S3.EXACT, S3.COMMON
POTOLOK_N = 120
Spec = S3.Spec
BASE_REGS = ("d", "w", "m", "J0")  # классическая HAR-J (ABD 2007): d, w, m, один скачок ln J_t
BASE = {1: Spec(BASE_REGS, "pool"), 5: Spec(BASE_REGS, "fe")}
BASE_NAME = {1: "Cj", 5: "Cjfe"}
DIMS = {1: ("C", "R", "F"), 5: ("P", "C", "R", "F")}  # порядок цепочек объявлен в карточке, разд. 3
CHAIN = {"P": ("P1",), "C": ("C1",), "R": ("R1", "R2"), "F": ("F1",)}
WHAT = {"P1": "свободные члены бумаг → общий", "C1": "без калибровки (КЛ0)", "R1": "переобучение раз в 2 года", "R2": "переобучение раз в 4 года",
        "F1": "без месячного члена"}
CONTROLS = {1: ("T1S.S1", "T1S2.R1", "T1U.K6x0"), 5: ("T1-U5-K6x0",)}  # HAR-RV: контроль, не замена (ряды FIX, КЛ1)
CONTROL_MAIN = {1: "T1S.S1", 5: "T1-U5-K6x0"}  # против него — справочная графа «потеря против HAR-RV»
CONTROL_PARAMS = {"T1S.S1": 5, "T1S2.R1": 5, "T1U.K6x0": 21, "T1-U5-K6x0": 21}
FINAL_ID = "T1-FULL-FINAL"
# спецификации версий HAR-J в FIX (регрессоры, свободный член); версии листов S4 — по идентификатору `T1S4.h<h>.<имя>`
SERIES_SPECS = {FINAL_ID: (S3.FINAL_REGS, "fe"), "T1S.S1": (("d", "w", "m"), "pool"), "T1S2.R1": (("d", "w", "m"), "pool"),
                "T1U.K6x0": (("d", "w", "m"), "fe"), "T1-U5-K6x0": (("d", "w", "m"), "fe")}
CODE_FILES = ("s4_spec.py", "s4_tables.py", "s4_run.py")
EXT = S3.EXT + tuple(f"t1s3/{n}" for n in ("s3_spec.py", "s3_calc.py", "s3_tables.py"))


def apply(sp: Spec, comp: str) -> Spec:
    if comp == "P1":
        return replace(sp, het="pool")
    if comp == "C1":
        return replace(sp, kls=("KL0",))
    if comp in ("R1", "R2"):
        return replace(sp, k={"R1": 2, "R2": 4}[comp])
    if comp == "F1":
        if "m" not in sp.regs:
            raise ValueError("F1: месячного члена уже нет")
        return replace(sp, regs=tuple(r for r in sp.regs if r != "m"))
    raise ValueError(f"компонент {comp!r}")


def build(h: int, comps: tuple) -> Spec:
    sp = BASE[h]
    for c in comps:
        sp = apply(sp, c)
    return sp


def name_of(h: int, comps: tuple) -> str:
    return BASE_NAME[h] if not comps else comps[0] if len(comps) == 1 else "Z." + "".join(comps)


def comps_of(h: int, name: str) -> tuple:
    if name == BASE_NAME[h]:
        return ()
    return tuple(re.findall(r"[PCRF]\d", name[2:])) if name.startswith("Z.") else (name,)


def ids_of(name: str, sp: Spec) -> list:
    """Пары кандидата: ряд без КЛ и по каждому допустимому варианту КЛ; у «без калибровки» — одна пара."""
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in sp.kls if v != "KL0"]


def series_path(name: str, kl: str, window: str, h: int):
    return OUT / f"T1s4.{name}.{kl}.{window}.h{h}.parquet"


def s3_cj_path(kl: str, window: str):
    return S3.series_path("Cj", kl, window)


def has_jump(regs: tuple) -> bool:
    return any(r.startswith("J") for r in regs)


def spec_of_series_id(sid: str) -> tuple:
    """(регрессоры, свободный член) версии HAR-J по идентификатору ряда; неизвестный — KeyError (роль без спецификации не проходит тест)."""
    if sid in SERIES_SPECS:
        return SERIES_SPECS[sid]
    m = re.fullmatch(r"T1S4\.h(\d+)\.(.+)", sid)
    if m and int(m[1]) in HS:
        h = int(m[1])
        sp = build(h, comps_of(h, m[2]))
        return sp.regs, sp.het
    m = re.fullmatch(r"T1S5\.h1\.(.+)", sid)
    if m:
        from models_v2.gl3v.t1s5 import spec as S5  # t1s5.spec импортирует этот модуль: отложенный импорт

        try:
            sp = S5.build(S5.comps_of(m[1]))
        except ValueError:
            raise KeyError(sid) from None
        return sp.regs, sp.het
    m = re.fullmatch(r"T1S7\.h(\d+)\.(.+)", sid)
    if m:
        from models_v2.gl3v.t1s7 import spec as S7  # отложенный импорт: листы S5–S7 импортируют этот модуль

        if int(m[1]) not in S7.HS:
            raise KeyError(sid)
        try:
            sp = S7.build(int(m[1]), m[2])
        except ValueError:
            raise KeyError(sid) from None
        # регрессоры версии S7: блок RV (d_wm — d, w, m; dwm_sum — один член; ewma — один член) и блок скачков (jump = False — контроль HAR-RV)
        rv = {"d_wm": ("d", "w", "m"), "dwm_sum": ("dwm",), "ewma": ("ewma",)}[sp.rv]
        return rv + (("J0",) if sp.jump else ()), sp.het
    m = re.fullmatch(r"T1c10\.(.+)", sid)
    if m:
        from models_v2.gl3v.t1c10 import c10_spec as C10  # отложенный импорт, как выше

        if m[1] in C10.J1:  # h = 22: три наклона RV, один столбец скачков, свободные члены бумаг (`FINAL_CFG`)
            return ("d", "w", "m", "J0"), C10.FINAL_CFG["het"]
        sp = C10.h5_spec(m[1])  # неизвестное имя — KeyError
        return sp.regs, sp.het
    m = re.fullmatch(r"UPR8\.(HJ\d+)\.([A-Za-z0-9]+)", sid)
    if m:
        from models_v2.gl3v.upr8 import lad as LAD  # отложенный импорт: как выше
        from models_v2.gl3v.upr8 import spec as U8

        if m[1] not in U8.CAND or m[2] not in U8.CAND[m[1]]:
            raise KeyError(sid)
        sp = LAD.merged(m[1], [m[2]])  # собственная спецификация ступени UPR8 (база клетки + изменения ступени)
        rv = {"dwm": ("d", "w", "m"), "d_wm": ("d", "wm"), "sum": ("dwm",), "w_m": ("d", "w_m"), "wm": ("wm",)}[sp.rv]
        return rv + (("J0",) if sp.jump else ()), sp.het
    m = re.fullmatch(r"UPR11\.(HJ\d+)\.([A-Za-z0-9]+)", sid)
    if m:
        import json  # noqa: PLC0415

        from models_v2.gl3v.upr11 import harj as H11  # отложенный импорт: как выше
        from models_v2.gl3v.upr11 import lad as L11
        from models_v2.gl3v.upr11 import spec as U11

        cell, k = m[1], m[2]
        if cell not in U11.CELLS:
            raise KeyError(sid)
        if k in U11.CAND[cell]:
            ks = [k]
        elif k in U11.COMBO:  # сочетание: его ступени записаны в решении клетки
            dec = L11.dec_path(cell)
            if not dec.exists():
                raise KeyError(sid)
            ks = next((s["steps"] for s in json.loads(dec.read_text())["steps"] if s["id"] == sid), None)
            if not ks:
                raise KeyError(sid)
        else:
            raise KeyError(sid)
        sp = U11.cfg_of(cell, ks)
        return tuple(n.replace("+", "") for n in H11.NAMES[sp.rv]) + (("J0",) if sp.jump else ()), sp.het
    raise KeyError(sid)


def roles_without_jump(manifests: dict) -> list:
    """Роли HAR-J (`r4.roles` не пусто) в манифестах FIX {h: манифест} без регрессора скачков; неизвестная спецификация — тоже нарушение."""
    bad = []
    for h, man in manifests.items():
        for v in man["versions"]:
            roles = v.get("r4", {}).get("roles", [])
            if v.get("model") != "HAR-J" or not roles:
                continue
            try:
                ok = has_jump(spec_of_series_id(v["series_id"])[0])
            except KeyError:
                ok = False
            if not ok:
                bad.append((int(h), v["series_id"], tuple(roles)))
    return bad


def code_sha() -> str:
    d = G / "t1s4"
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


n_params, n_components, refits = S3.n_params, S3.n_components, S2.refits
