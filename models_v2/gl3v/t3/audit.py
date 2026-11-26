"""T3-F: аудит кэша рядов цикла 1. Только чтение: ничего не пишет и не считает.

Для каждого ряда с JSON сверяется `spec` и `k` из JSON с тем, что решения цепочки (chain_h*.json: список принятых ступеней по порядку)
давали на момент использования; для рядов без JSON (K, S1e_K*) — params_sha строки реестра с пересчётом по ключу v1 (без хэша данных).
Запуск: python3 -m models_v2.gl3v.t3.audit [h …]
"""
from __future__ import annotations

import json
import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3 import core, eng, fstage, s4, stage

NORM = lambda x: json.dumps(json.loads(json.dumps(x, default=float)), sort_keys=True)  # noqa: E731


def sha_v1(spec: dict, h: int, seeds) -> str:
    """Ключ реестра до исправления Д5 (без хэша данных)."""
    import hashlib
    return hashlib.sha256(json.dumps([spec, h, list(seeds), core.load_params(h)], sort_keys=True, default=str).encode()).hexdigest()


def spec_before(ch: dict, idx: int) -> dict:
    """Спецификация цепочки после принятых ступеней accepted[:idx] (как в stage.commit; K спецификацию не меняет)."""
    spec = eng.mk()
    for a in ch["accepted"][:idx]:
        n = a.get("chosen")
        if n and n != "S1e" and a["stage"] != "K":
            spec = stage.CFGS[n][0](spec)
    return spec


def group_of(ch: dict, name: str):
    name = "S1b" if name == "S1e" else name  # S1e считалась в той же ступени S1, что S1b/S1d
    for i, a in enumerate(ch["accepted"]):
        if isinstance(a["stage"], list) and name in a["stage"]:
            return i
    return None


def s1e_bases(h: int, ch: dict) -> list:
    """S1e не входит в группы ступеней; цепочка на момент её запуска — по порядку строк decisions_h*.jsonl:
    группы, чьи члены все записаны раньше S1e, могли быть приняты до неё (n) или ещё нет (n − 1)."""
    cfgs = [json.loads(x)["cfg"] for x in stage.paths(h)[1].read_text().splitlines()]
    line = cfgs.index("S1e")
    n = sum(1 for a in ch["accepted"] if isinstance(a["stage"], list) and all(cfgs.index(s) < line for s in a["stage"] if s in cfgs))
    return [spec_before(ch, i) for i in sorted({max(0, n - 1), n})]


def expected(h: int, cfg: str, ch: dict):
    """(спецификации-кандидаты, k) ожидаемые для cfg или None, если ряд не из ступеней S0…S5."""
    name, chain = cfg.removeprefix("T3."), cfg.endswith("@c")
    name = name.removesuffix("@c")
    if name == "S1a.r2":
        return [eng.mk()], None
    if name not in stage.CFGS:
        return None
    op, _, _, solo, _ = stage.CFGS[name]
    if chain and name == "S1e":
        return [stage.ensure_s1e(cfg, b, h) for b in s1e_bases(h, ch)], None
    if chain:
        i = group_of(ch, name)
        if i is None:
            return None
        base = spec_before(ch, i)
    else:
        base = eng.mk() if not solo else stage.CFGS_SPEC(h, solo)
    return [stage.ensure_s1e(cfg, base, h) if name == "S1e" else op(base)], None


def expected_all(h: int, cfg: str, ch: dict):
    name = cfg.removeprefix("T3.")
    fs, fk, _ = fstage.final_spec(h)
    if name in ("S4a", "S4s", "S4b"):
        return [{**spec_before(ch, len(ch["accepted"])), "hp_by_year": {str(Y): hp for Y, hp in s4.choices(h, name).items()}}], ch["k"]
    if name == "F":
        return [fs], fk
    if name.startswith("C2p"):
        return [{**fs, "perm": int(name[3:])}], fk
    if name.startswith("Fnb."):
        _, axis, sg = name.split(".")
        ax = {a: (f, k) for a, f, k in fstage.NB}[axis]
        return [fstage.neighbor(fs, h, axis, *ax, 1 if sg == "p" else -1)], fk
    return expected(h, cfg, ch)


def decisions_audit(h: int, ch: dict) -> list:
    """База сравнения «по цепочке» в каждой записи решений = база цепочки на момент ступени (повтор commit по записям)."""
    recs = [json.loads(x) for x in stage.paths(h)[1].read_text().splitlines()]
    rows = []
    for r in recs:
        if "chain" not in r or r["cfg"] in ("S1e", "S1e_K1", "S1e_K5"):
            continue
        name = r["cfg"]
        i = group_of(ch, name)
        if i is None:  # K и S4 — после всех ступеней S1…S5
            i = len(ch["accepted"]) - (1 if name in stage.post.KINDS else 0)
        base = stage.S1A
        for a in ch["accepted"][:i]:
            if isinstance(a["stage"], list) and a.get("chosen"):
                base = [x for x in recs if x["cfg"] == a["chosen"]][-1]["cand_chain"]
        if name in ("S4a", "S4s", "S4b"):
            base = stage.k_base(ch)
        ok = r["chain"]["base"] == base
        rows.append((f"решение {name}", h, "-", "ok(решение)" if ok else "РАСХОЖДЕНИЕ", "" if ok else f"base в записи {r['chain']['base']} ≠ {base}"))
    return rows


def audit(h: int) -> list:
    ch = stage.chain_get(h)
    rows = []
    for p in sorted(eng.OUT.glob(f"*.h{h}.s*.json")):
        meta = json.loads(p.read_text())
        cfg = meta["cfg"]
        if "spec" not in meta:  # ряды ядра core (S0, S1a): спецификации нет, есть boosting
            want = {"T3.S0": "dart", "T3.S1a": "gbdt"}.get(cfg)
            ok = meta.get("boosting") == want
            rows.append((cfg, h, meta["seed"], "ok(core)" if ok else "РАСХОЖДЕНИЕ", f"boosting={meta.get('boosting')}"))
            continue
        exp = expected_all(h, cfg, ch)
        if exp is None:
            rows.append((cfg, h, meta["seed"], "нет правила", ""))
            continue
        ok_spec, ok_k = NORM(meta["spec"]) in [NORM(s) for s in exp[0]], meta.get("k") == exp[1]
        rows.append((cfg, h, meta["seed"], "ok" if ok_spec and ok_k else "РАСХОЖДЕНИЕ", "" if ok_spec and ok_k else f"spec_ok={ok_spec} k_json={meta.get('k')} k_ожид={exp[1]}"))
    regs = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(h)}
    for cfg in sorted({r[0] for r in rows if r[3] == "ok"}):  # ключ реестра при регистрации = ключ v1 спецификации из JSON
        if cfg not in regs:
            continue
        m = json.loads(next(eng.OUT.glob(f"{cfg}.h{h}.s*.json")).read_text())
        keys = {sha_v1({**m["spec"], "_k": m.get("k")}, h, sd) for sd in ((42,), (42, 43, 44))}
        keys |= {sha_v1(m["spec"], h, sd) for sd in ((42,), (42, 43, 44))}
        if regs[cfg]["params_sha"] not in keys:
            rows.append((cfg, h, "-", "ключ реестра ≠ JSON", "params_sha строки reg не пересчитывается по спецификации ряда (другая форма ключа при регистрации)"))
    for k in stage.post.KINDS:  # K-ряды без JSON: ключ реестра
        for cfg, base in ((f"T3.{k}", stage.S1A), (f"T3.{k}@c", ch["base_cfg"])):
            r = regs.get(cfg)
            if r:
                same = r["params_sha"] == sha_v1({"k": k, "base": base}, h, stage.SEEDS3)
                rows.append((cfg, h, "-", "ok(реестр)" if same else "РАСХОЖДЕНИЕ", "" if same else f"база в ключе ≠ {base}"))
    return rows + decisions_audit(h, ch)


if __name__ == "__main__":
    hs = [int(a) for a in sys.argv[1:]] or [1, 5, 22]
    bad = 0
    for h in hs:
        res = audit(h)
        bad += sum(r[3] == "РАСХОЖДЕНИЕ" for r in res)
        for r in res:
            if r[3] != "ok":
                print(*r, sep="\t")
        print(f"h={h}: рядов проверено {len(res)}, расхождений {sum(r[3] == 'РАСХОЖДЕНИЕ' for r in res)}, без правила {sum(r[3] == 'нет правила' for r in res)}")
    sys.exit(1 if bad else 0)
