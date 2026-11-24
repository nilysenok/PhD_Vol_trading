"""AB, Т-А2: `models_v2/s18/dab_reg.py` — регистрация координатором (CARD разд. 5, 9 «процесс»; STAT_PLAN разд. 4; GATES_KA2 G5, G6, G9).
`--dry-run` ничего не пишет; `--write` — все отказы до первой записи (№ 174); N = 1105 / 3967 из констант, не число строк (№ 103), не максимум по ключам (№ 178), не n ключа UE; проверка реестра по id, не по позиции (№ 164); REG.json; CLI под `__main__` (№ 187).
Запись — только на временной копии корня в scratchpad (синтетические CHECKPOINT / ALL_TRIALS / CARD / REG / ADMIT; боевые файлы не читаются); мутанты — `test_s18_dab_reg_mut.py`."""
from __future__ import annotations

import json

import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_reg as G
from models_v2.s18 import dab_rule as R

guard = X.guard
NOW = X.NOW


def ctx(r):
    return X.paths(r)


def edit_reg(f):
    return lambda r: X.edit_json(ctx(r)["reg"], f, indent=1, keep_format=False)


def edit_ck(f, keep=True):
    return lambda r: X.edit_json(ctx(r)["ck"], f, indent=2, keep_format=keep)


def in_trials_middle(r):
    p = ctx(r)["tr"]
    ln = p.read_text(encoding="utf-8").splitlines(True)
    ln.insert(3, "AB-c,чужая,ф,п,зарегистрирована,01.11.2026 10:00:00\n")
    p.write_text("".join(ln), encoding="utf-8")


def out_file(r):
    o = ctx(r)["out"]
    o.mkdir(parents=True)
    (o / "AB-j.parquet").write_bytes(b"x")


def corrupt_reg(r):
    ctx(r)["reg"].write_text("{не json", encoding="utf-8")


CASES = {
    "нет ADMIT.json": dict(admit=False),
    "admitted = false": dict(edit=lambda r: ctx(r)["admit"].write_text('{"v": "dab-admit-1", "admitted": false}', encoding="utf-8")),
    "admitted — строка": dict(edit=lambda r: ctx(r)["admit"].write_text('{"v": "dab-admit-1", "admitted": "true"}', encoding="utf-8")),
    "ADMIT v чужой": dict(edit=lambda r: ctx(r)["admit"].write_text('{"v": "x", "admitted": true}', encoding="utf-8")),
    "REG: card_sha256 чужой": dict(edit=edit_reg(lambda d: d.update(card_sha256="0"))),
    "REG: роль AB-a main": dict(edit=edit_reg(lambda d: d["rows"][1].update(role="main"))),
    "REG: три строки": dict(edit=edit_reg(lambda d: d["rows"].pop())),
    "REG: пустое поле": dict(edit=edit_reg(lambda d: d["rows"][0].update(formula=" "))),
    "REG: чужая команда": dict(edit=edit_reg(lambda d: d.update(team="UE"))),
    "REG: чужая версия": dict(edit=edit_reg(lambda d: d.update(v="dab-reg-2"))),
    "REG: нет файла": dict(reg=False),
    "REG: не JSON": dict(edit=corrupt_reg),
    "база n = 1098": dict(base_n=1098),
    "база n_wide ≠ 3959": dict(edit=edit_ck(lambda d: d["S.UE.registered"].update(n_wide=3960))),
    "нет ключа базы UE": dict(edit=edit_ck(lambda d: d.pop("S.UE.registered"))),
    "ключ S.AB.registered уже есть": dict(edit=edit_ck(lambda d: d.__setitem__("S.AB.registered", {}))),
    "ключ позже базы (N устарел)": dict(edit=edit_ck(lambda d: d.__setitem__("S.ZZ2.registered", dict(registered_at="30.11.2026 10:00:00", n=1)))),
    "формат CHECKPOINT: indent 2": dict(edit=edit_ck(lambda d: None, keep=False)),
    "id уже в реестре (в конце)": dict(edit=lambda r: ctx(r)["tr"].write_text(ctx(r)["tr"].read_text(encoding="utf-8") + "AB-j,x,x,x,x,x\n", encoding="utf-8")),
    "id уже в реестре (не среди последних)": dict(edit=in_trials_middle, tail=6),
    "реестр позже прогона": dict(edit=out_file),
}


def mk(spec: dict):
    r = X.mkroot(admit=spec.get("admit", True), reg=spec.get("reg", True), base_n=spec.get("base_n", 1101), tail_rows=spec.get("tail", 0))
    if "edit" in spec:
        spec["edit"](r)
    return r


def key_ok(k: dict, r, prior: bytes) -> None:
    p = ctx(r)
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"]) == (1105, 1101, 3967, 3959, 4) and k["ids"] == list(R.IDS) and k["roles"] == G.ROLES, "N, N_wide, база, роли"
    assert k["registered_at"] == NOW and k["card_sha256"] == X.sha(p["doc"] / "CARD.md") and k["plan_sha256"] == X.sha(p["doc"] / "STAT_PLAN.md"), "время, sha карточки и плана"
    assert k["reg_sha256"] == X.sha(p["reg"]) and k["admit_sha256"] == X.sha(p["admit"]), "sha REG.json и ADMIT.json"
    assert k["code_sha256"] == {f: X.sha(X.S18 / f) for f in ("dab_core.py", "dab_rule.py", "dab_reg.py")}, "sha кода"
    assert k["prior_bytes"] == len(prior) and k["prior_sha256"] == X.hashlib.sha256(prior).hexdigest(), "prior"


def scen_reg(mod) -> None:
    r = X.mkroot()
    p, t0 = ctx(r), X.tree(r)
    dry = mod.register(r, NOW, write=False)
    assert X.tree(r) == t0 and dry["admit"] == [] and not list(r.rglob("*.tmp")), "dry-run: ничего не записано"
    key_ok(dry["key"], r, p["tr"].read_bytes())
    for tail, no_nl, nm in ((30, False, "37 строк реестра"), (0, True, "реестр без завершающего перевода строки")):
        rr = X.mkroot(tail_rows=tail, no_final_nl=no_nl)
        before = ctx(rr)["tr"].read_bytes().decode("utf-8")
        k = mod.register(rr, NOW, write=True)["key"]
        assert k["n"] == 1105 and k["n_wide"] == 3967, "%s: N из констант, не число строк, не максимум по ключам (ключ-приманка n = 2000)" % nm
        lines = ctx(rr)["tr"].read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(before.splitlines()) + 4 and [ln.split(",")[0] for ln in lines[-4:]] == list(R.IDS) and ctx(rr)["tr"].read_text(encoding="utf-8").startswith(before), "%s: четыре строки дописаны по id" % nm
    nd = mod.register(X.mkroot(admit=False), NOW, write=False)
    assert nd["admit"], "dry-run без ADMIT печатает отказ, не падает"
    p2 = X.mkroot()
    ck0, tr0 = json.loads(ctx(p2)["ck"].read_text(encoding="utf-8")), ctx(p2)["tr"].read_bytes()
    out = mod.register(p2, NOW, write=True)
    ck1 = json.loads(ctx(p2)["ck"].read_text(encoding="utf-8"))
    assert {k: v for k, v in ck1.items() if k != R.KEY} == ck0 and set(ck1) - set(ck0) == {R.KEY}, "остальные ключи побитно"
    assert ctx(p2)["ck"].read_text(encoding="utf-8") == X.dump(ck1) and ctx(p2)["tr"].read_bytes().startswith(tr0), "формат CHECKPOINT, реестр только дописан"
    key_ok(ck1[R.KEY], p2, tr0)
    assert out["key"] == ck1[R.KEY] and not list(p2.rglob("*.tmp")), "ключ = записанному, tmp нет"
    t1 = X.tree(p2)
    X.refuses(lambda: mod.register(p2, "24.11.2026 12:05:00", write=True), "повторная запись")
    assert X.tree(p2) == t1, "повтор: дерево равно"
    for nm, spec in CASES.items():
        rc = mk(spec)
        t = X.tree(rc)
        X.refuses(lambda: mod.register(rc, NOW, write=True), nm)
        assert X.tree(rc) == t and not list(rc.rglob("*.tmp")), "%s: отказ до записи, дерево равно" % nm


def scen_cli(mod) -> None:
    rc, out = X.cli(mod.__file__, ["--zzz"], as_main=False)
    assert rc == 0 and out == "", "import исполнил main: rc %s %r" % (rc, out[:80])
    for a in ([], ["--zzz"]):
        rc, out = X.cli(mod.__file__, a, as_main=True)
        assert rc == 2 and "использование" in out, "аргументы %s: rc %s" % (a, rc)
    r = X.mkroot()
    t0 = X.tree(r)
    rc, out = X.cli(mod.__file__, ["--dry-run"], root=r, as_main=True)
    assert rc == 0 and "ничего не записано" in out and "AB-j · main" in out and X.tree(r) == t0, "--dry-run на копии: rc 0, дерево равно"
    r2 = X.mkroot(admit=False)
    t2 = X.tree(r2)
    rc, out = X.cli(mod.__file__, ["--write"], root=r2, as_main=True)
    assert rc != 0 and X.tree(r2) == t2, "--write без ADMIT: отказ, дерево равно"
    r3 = X.mkroot()
    rc, out = X.cli(mod.__file__, ["--write"], root=r3, as_main=True)
    assert rc == 0 and "зарегистрировано 4 строк; N = 1105, N_wide = 3967" in out and R.require(R.Paths(r3))["n"] == 1105, "--write на копии: запись, require проходит"


def test_register_honest():
    scen_reg(G)


def test_cli_honest():
    scen_cli(G)


def test_roles_and_ids_constants():
    assert G.ROLES == {"AB-j": "main", "AB-a": "ctrl", "AB-b": "ctrl", "AB-c": "ctrl"} and (G.N_BASE, G.NW_BASE, G.ROWS, G.N, G.NW) == (1101, 3959, 4, 1105, 3967)
    assert (R.N_REG, R.NW_REG) == (1105, 3967) and R.KEY == "S.AB.registered" and R.IDS == ("AB-j", "AB-a", "AB-b", "AB-c")
