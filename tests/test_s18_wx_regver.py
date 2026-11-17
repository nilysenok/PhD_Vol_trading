"""W9-X, переразметка `REG.json` после допуска (координатор, 02:31, Ж-287): у W9-U1ne `role: ctrl, vs: [W9-U1n]` → `role: abl, kind: retrain`. Образец — `a_reg_marking` W6 (`test_s18_wq_ver.py`).
Замороженная версия — коммит 26dfdb00 (sha в ADMIT.json). Допуск (`ADMIT.json`) и замороженный `wx_chk` не меняются: `wx_chk.k_reg()` обязана сообщать ровно об этой переразметке."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess

import test_s18_wx_ver as V

OUTD = V.ROOT / "docs/otchety/harj_struct/W9/X"
REG_BASE = "26dfdb00"
REG_REL = "docs/otchety/harj_struct/W9/X/REG.json"
MSG = ("REG.json: роли [('W9-U1n', 'main'), ('W9-U1ne', 'abl')] ≠ [('W9-U1n', 'main'), ('W9-U1ne', 'ctrl')], "
       "пустые поля, card_sha256 ≠ CARD.md или отказ разбора ()")


def admit_files() -> dict:
    return json.loads((OUTD / "ADMIT.json").read_text(encoding="utf-8"))["sha256"]["files"]


def frozen_raw() -> bytes:
    raw = subprocess.run(["git", "show", "%s:%s" % (REG_BASE, REG_REL)], cwd=V.ROOT, capture_output=True, check=True).stdout
    assert hashlib.sha256(raw).hexdigest() == admit_files()[REG_REL], "версия %s ≠ sha в ADMIT.json" % REG_BASE
    return raw


def a_reg_marking(cur=None, base=None):
    """REG.json = замороженная версия с единственным расхождением: у W9-U1ne role ctrl → abl, vs [W9-U1n] → kind retrain (всё остальное, включая U1n, побайтно в смысле JSON)."""
    cur = cur if cur is not None else json.loads((OUTD / "REG.json").read_text(encoding="utf-8"))
    base = base if base is not None else json.loads(frozen_raw().decode("utf-8"))
    exp = copy.deepcopy(base)
    for r in exp["rows"]:
        if r["id"] == "W9-U1ne":
            assert r["role"] == "ctrl" and r["vs"] == ["W9-U1n"]
            r["role"], r["kind"] = "abl", "retrain"
            del r["vs"]
    assert cur == exp, "REG.json отличается от замороженной версии не только переразметкой W9-U1ne"


def a_files_since_admit(now=None, cur_reg=None):
    """Файлы команды = `ADMIT.json`; допустимое расхождение — только REG.json, и только при a_reg_marking."""
    rec = admit_files()
    now = now if now is not None else {f: hashlib.sha256((V.ROOT / f).read_bytes()).hexdigest() for f in rec}
    diff = sorted(f for f in rec if now[f] != rec[f])
    assert set(diff) <= {REG_REL}, "изменены файлы команды после допуска: %s" % diff
    if diff:
        a_reg_marking(cur_reg)


def a_k_reg(xc):
    """`k_reg()` сообщает ровно о переразметке роли W9-U1ne (точный текст) и ни о чём другом."""
    assert xc.k_reg() == [MSG], "k_reg: %s" % xc.k_reg()


def mutated(fn):
    cur = json.loads((OUTD / "REG.json").read_text(encoding="utf-8"))
    fn(cur)
    return cur


MUT = {
    "TX-r01_formula_U1n": lambda c: c["rows"][0].__setitem__("formula", c["rows"][0]["formula"] + " "),
    "TX-r02_params_U1n": lambda c: c["rows"][0].__setitem__("params", "x"),
    "TX-r03_name_U1n": lambda c: c["rows"][0].__setitem__("name", "x"),
    "TX-r04_status_U1n": lambda c: c["rows"][0].__setitem__("status", "кандидат"),
    "TX-r05_rol_U1n": lambda c: c["rows"][0].__setitem__("role", "ctrl"),
    "TX-r06_formula_U1ne": lambda c: c["rows"][1].__setitem__("formula", "x"),
    "TX-r07_kind_U1ne": lambda c: c["rows"][1].__setitem__("kind", "transfer"),
    "TX-r08_rol_U1ne_ctrl": lambda c: c["rows"][1].__setitem__("role", "ctrl"),
    "TX-r09_vs_ostalsya": lambda c: c["rows"][1].__setitem__("vs", ["W9-U1n"]),
    "TX-r10_note": lambda c: c.__setitem__("note", c["note"] + "."),
    "TX-r11_card_sha": lambda c: c.__setitem__("card_sha256", "0" * 64),
    "TX-r12_tretya_stroka": lambda c: c["rows"].append(copy.deepcopy(c["rows"][1])),
}
REG_MUT_ROLE = {"TX-r05_rol_U1n", "TX-r08_rol_U1ne_ctrl"}
