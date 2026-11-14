"""Проверки листа AC-SYN, часть 2: Y.G1 (`check_pre`), Y.G3 (`check_freeze`), Y.G4 (`check_iso`), A.G2 (`check_weak`). ТОЛЬКО ЧТЕНИЕ (оболочка `ac_syn_chk.run` сверяет sha выходов до и после, AC-M12).
Запуск: `python3 -W ignore -m models_v2.s18.ac_syn --check-pre | --check-freeze | --check-iso | --check-weak`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import inspect
from datetime import datetime

import numpy as np

from models_v2.s18 import ac_freeze as AF
from models_v2.s18 import ac_syn as S
from models_v2.s18 import ac_syn_chk as K
from models_v2.s18 import ac_syn_der as D
from models_v2.s18 import ac_tune as AT
from models_v2.s18 import ac_world as AC
from models_v2.s18 import iv_syn as IS

ROOT = S.ROOT


def _z(ent, kind: str = "cal") -> np.ndarray:
    return IS.noise(np.random.default_rng(np.random.SeedSequence(list(ent))), AC.N, kind)


def seed_problems(valid: list, others: list) -> list:
    pool = {o.tobytes() for o in others}
    hit = sum(v.tobytes() in pool for v in valid)
    return [] if hit == 0 else ["проверочный Z совпал с другим набором: %d" % hit]


def check_seeds(R: int) -> list:
    bad = []
    if tuple(S.SEED) != (20261114, 271, 2) or AC.SEEDS["valid"] != S.SEED or AC.SEEDS["tune"] != (20261114, 271, 1):
        bad.append("сиды набора ≠ объявленным (AC-M6)")
    for kind in ("cal", "stress"):
        valid = [_z([*S.SEED, r], kind) for r in range(R)]
        others = [_z([*AC.SEEDS["tune"], r], kind) for r in range(R)] + [_z([20261113, 268, r], kind) for r in range(R)] + [_z([20261114, 269, r], kind) for r in range(R)] + [_z([20261114, 269, 998], kind)]
        others += [_z([20261114, 270, 1, r], kind) for r in range(R)] + [_z([20261114, 270, 2, r], kind) for r in range(R)] + [_z([20261113, r], kind) for r in range(R)]
        others += [IS.noise(np.random.default_rng(9000 + r), AC.N, kind) for r in range(R)]
        bad += ["%s: %s" % (kind, x) for x in seed_problems(valid, others)]
        for nm, mut in (("настроечному", [_z([*AC.SEEDS["tune"], r], kind) for r in range(R)]), ("серии 268", [_z([20261113, 268, r], kind) for r in range(R)])):
            if not seed_problems(mut, others):
                bad.append("мутант AC-M6 «проверочный = %s» не пойман" % nm)
    return bad


def _flag_sites() -> list:
    src = ast.parse(inspect.getsource(S))
    fns = [f for f in ast.walk(src) if isinstance(f, ast.FunctionDef)]
    calls = [f.name for f in fns for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "set_valid_flag"]
    users = [f.name for f in fns if f.name != "_init" and any(isinstance(n, ast.Name) and n.id == "_init" for n in ast.walk(f))]
    return [] if (calls, users) == (["_init"], ["run"]) else ["флаг проверочного сида ставится не только из `_init` пула `run` (%s, %s)" % (calls, users)]


def check_pre() -> list:
    """Y.G1; любой сбой чтения или порчи ключей — строкой замечания, не исключением."""
    try:
        return _check_pre()
    except (KeyError, TypeError, ValueError, SystemExit, OSError) as e:
        return ["check_pre: входы S.AC.OR / S.AC.TUNE / S.AC.FREEZE отсутствуют или испорчены: %s %r" % (type(e).__name__, e)]


def _check_pre() -> list:
    cp = S.load()
    R = int(cp[S.TUNE_KEY]["R"])
    bad = check_seeds(R) + S.pre(R, cp)
    mut = {"нет S.AC.OR": {k: v for k, v in cp.items() if k != S.OR_KEY}, "verdict ≠ «годен»": {**cp, S.OR_KEY: {**cp[S.OR_KEY], "verdict": "AC-DEC-0п"}},
           "нет S.AC.TUNE": {k: v for k, v in cp.items() if k != S.TUNE_KEY}, "Н.1 не пройдена": {**cp, S.TUNE_KEY: {**cp[S.TUNE_KEY], "n1_ok": False}},
           "нет S.AC.OR.weak": {**cp, S.OR_KEY: {k: v for k, v in cp[S.OR_KEY].items() if k != "weak"}}}
    bad += ["мутант Y.G1 «%s» не пойман" % k for k, c in mut.items() if not S.pre_in(R, c)]
    bad += [] if S.pre_in(R + 1, cp) else ["мутант «R ≠ S.AC.TUNE.R» не пойман"]
    bad += _flag_sites()
    try:
        AC.z_of("valid", 0)
        bad.append("ac_world.z_of('valid') без флага не отказал")
    except SystemExit:
        pass
    if S.FREEZE_KEY not in cp:
        return bad + ["нет S.AC.FREEZE (Y.G1 выполняется после AC-FREEZE)"]
    fr = cp[S.FREEZE_KEY]
    if not AF.problems({**fr, "modules": {**fr["modules"], sorted(fr["modules"])[0]: "0" * 64}}, cp):
        bad.append("мутант «sha модуля ≠ FREEZE» не пойман")
    try:
        S.run(R + 1)
        bad.append("run(R + 1) не отказал до расчёта")
    except SystemExit:
        pass
    return bad


def check_freeze() -> list:
    cp = S.load()
    key, fr = cp[S.KEY], cp[S.FREEZE_KEY]
    ref = {**fr["modules"], **fr["specs"]}
    bad = ["sha %s: %s ≠ FREEZE" % (r, w) for w in ("before", "after") for r, h in key["sha_" + w].items() if h != ref.get(r)]
    t0 = datetime.strptime(key["started_at"], "%d.%m.%Y %H:%M:%S").timestamp()
    bad += ["mtime %s позже started_at" % r for r in fr["modules"] if (ROOT / r).stat().st_mtime > t0]
    return bad + AF.problems(fr, cp) + (["sha_before ≠ sha_after"] if key["sha_before"] != key["sha_after"] else [])


def check_iso() -> list:
    from models_v2.s18 import al_syn_chk as ASC
    from models_v2.s18 import amd_guard
    bad, saved, flag = [], list(AC.CALLS), AC._flag["valid"]
    AC.CALLS.clear()
    AC.set_valid_flag(True)
    try:
        z = AC.z_of("valid", 1, "cal")
        seen = list(AC.CALLS)
    finally:
        AC.set_valid_flag(flag)
        AC.CALLS[:] = saved                      # журнал вызовов шума — доказательство Y.G1: проверка его не загрязняет (класс № 43/185)
    if seen != [("valid", 1, "cal")] or not np.array_equal(z, _z([20261114, 271, 2, 1])):
        bad.append("шпион z_of: сид вне [20261114, 271, 2, r] или журнал CALLS %s" % seen)
    if AC.CALLS != saved:
        bad.append("журнал CALLS не восстановлен")
    if amd_guard.leaked():
        bad.append("READ_LOG с rv: %s" % amd_guard.leaked())
    for m in (S, D):
        bad += ["%s: %s" % (m.__name__, x) for x in ASC.bad_refs(inspect.getsource(m))]
    if "G.install()" not in "\n".join(inspect.getsource(S).split("\n")[:25]):
        bad.append("сторож amd_guard не первой строкой входа")
    if not np.all(AC.AL.ctx("AM", np.full(AC.N, 2.0)).x["rv"].to_numpy(float) == 2.0):
        bad.append("AC-M9: rv окна не заменён на Y до слоёв")
    return bad


def check_weak() -> list:
    """A.G2: S-weak′ — диагностика; сиды и R те же, что у допуска; Н.3 его не читает; мутанты AC-M26, AC-M29."""
    cp = S.load()
    R = int(cp[S.TUNE_KEY]["R"])
    bad = K.check_derive()
    if list(inspect.signature(AC.z_of).parameters) != ["name", "r", "kind"] or AC.SCEN["weak"] != ((0.3, 0.3, 0.0, 0.0, 0.0, 0.0), "cal") or S.LV["weak"] != {"B": ("AM", "AMT"), "A": ("AM", "AMT")}:
        bad.append("A.G3/A.G2: z_of имеет аргумент сценария, SCEN['weak'] или ряды S-weak′ ≠ объявленным")
    if not all(_z([*S.SEED, r]).tobytes() == _z([20261114, 271, 2, r]).tobytes() for r in range(3)):
        bad.append("Z S-weak′ ≠ Z допуска на сидах [20261114, 271, 2, r]")
    if "pick_R" in inspect.getsource(S) + inspect.getsource(D) or "weak" in inspect.getsource(AT.pick_R) or not S.pre_in(R + 1, cp):
        bad.append("AC-M26/AC-M29: Н.3 читает S-weak′ или R ≠ S.AC.TUNE.R не отказан")
    if "for r in range(R) for s in SCENS" not in inspect.getsource(S.run) or "weak" not in S.SCENS:
        bad.append("AC-M29: S-weak′ не на тех же R повторах в `run`")
    if S.KEY in cp:
        _, rows, _ = K._load()
        bad += K.weak_status_bad(S.derive(AT.flat_of(rows), R, S.gd_of(cp))) + ([] if "weak" in cp[S.KEY] else ["ключ S.AC.SYN без подключа weak"])
    return bad
