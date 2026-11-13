"""S-AM-DOC, тестировщик: общие помощники. API автора (по образцу iv_doc): `am_doc.current(rep, ckpt) -> str`, `am_doc.check(rep, ckpt) -> list`."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from models_v2.s18 import am_eval_cfg as C

REP, CKPT, ROOT = C.REP, C.CKPT, C.ROOT
REPORT = "S_AM_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1"
NUM = re.compile(r"(?<![\w.,])[+\-−]?\d+[.,]\d+(?![\w]|[.,]\d)")
ALLOWED = {0.15, 0.05, 0.1, 0.01, 1.0, 0.5}                      # пороги предрегистрации и шаги сетки


def sha_all(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clone(tmp: Path) -> tuple:
    rep = tmp / "rep"
    shutil.copytree(REP, rep)
    shutil.copy(CKPT, tmp / "CHECKPOINT.json")
    return rep, tmp / "CHECKPOINT.json"


def edit(p: Path, f) -> None:
    old = p.read_text(encoding="utf-8")
    new = f(old)
    assert new != old, "мутация не применилась к %s" % p.name
    p.write_text(new, encoding="utf-8")


def load(ck: Path) -> dict:
    return json.loads(ck.read_text(encoding="utf-8"))


def dump(ck: Path, j: dict) -> None:
    ck.write_text(json.dumps(j, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")


def resync(rep: Path, ck: Path) -> None:
    """Согласованная подмена: sha таблиц в ключах копии = sha изменённых файлов (№ 182 б)."""
    j = load(ck)
    j["S.AM.eval"]["outputs"] = {n: sha_file(rep / n) for n in j["S.AM.eval"]["outputs"]}
    j["S.AM.SYN"]["csv_sha256"] = sha_file(rep / "S_AM_SYN.csv")
    dump(ck, j)


def strip_noise(s: str) -> str:
    s = re.sub(r"\b\d{1,2}\.\d{2}\.\d{4}\b|\b\d{4}-\d\d-\d\d\b|\b\d\d:\d\d(:\d\d)?\b|\b[0-9a-f]{12,}\b|\bN\d+\.\d+\b|\b[VvТTZ]\d+\.\d+\b", " ", s)
    return s


def numbers(s: str) -> list:
    return [float(m.group().replace(",", ".").replace("−", "-")) for m in NUM.finditer(strip_noise(s))]


def flat(o) -> list:
    if isinstance(o, dict):
        return [x for v in o.values() for x in flat(v)]
    if isinstance(o, (list, tuple)):
        return [x for v in o for x in flat(v)]
    if isinstance(o, bool) or not isinstance(o, (int, float)):
        return []
    return [float(o)]


def reference(rep: Path, ck: Path) -> list:
    """Числа-источники, разобранные независимо от am_doc: таблицы, ключи, аудит, проверка."""
    ref = list(ALLOWED)
    for n in ("S_AM_SYN.csv", "S_AM_DEC.csv", "AM_AUDIT.md", "S_AM_SYN_VERIFY.md"):
        t = (rep / n).read_text(encoding="utf-8")
        ref += numbers(t) + [float(x) for x in re.findall(r"(?m)^[A-Za-z_.0-9]+,(-?[0-9.e-]+)", t) if re.fullmatch(r"-?[0-9.]+(e-?\d+)?", x)]
    j = load(ck)
    ref += flat({k: v for k, v in j.items() if k in ("S.AM.SYN", "S.AM.registered", "S.AM.eval")})
    return ref


def tokens(s: str) -> list:
    return [m.group() for m in NUM.finditer(strip_noise(s))]


def matches(tok: str, ref: list) -> bool:
    """Токен из текста = округление какого-то источника (или источника × 100) до числа знаков токена."""
    t = tok.replace(",", ".").replace("−", "-")
    dec = len(t.split(".")[1])
    x = float(t)
    return any(abs(round(w, dec) - x) < 1e-9 for v in ref for w in (v, v * 100, abs(v), abs(v) * 100))


def sections(txt: str) -> list:
    return [(p.split("\n", 1)[0].lower(), p) for p in re.split(r"(?m)^(?=#{2,3} )", txt) if p.startswith("##")]
