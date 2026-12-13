"""S-TA-DOC, тестировщик: общие помощники. API автора (по образцу am_doc): `ta_doc.current(rep, ckpt) -> str`, `ta_doc.check(rep, ckpt) -> list`.
Независимый разбор: числа и формулировки сверяются со своими таблицами/ключами, код автора для сверки не вызывается."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from models_v2.s18 import ta_eval_cfg as C

REP, CKPT, ROOT = C.REP, C.CKPT, C.ROOT
REPORT = "S_TA_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD"
BASES = ("S-RCK", "S-TAC", "S-TAX", "S-TAP")
SHOWN = ("S-RCD", "X1", "W5-G")
FAM = BASES + SHOWN + ("K1", "K2", "K3")                         # семейство Холма m = 10 (разд. 6.3)
NUM = re.compile(r"(?<![\w.,])[+\-−]?\d+[.,]\d+(?![\w]|[.,]\d)")
ALLOWED = {0.15, 0.05, 0.1, 0.01, 1.0, 0.5, 0.415, 0.0}          # пороги предрегистрации разд. 6 и шаги


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_all(d: Path) -> dict:
    return {p.name: sha_file(p) for p in sorted(d.iterdir()) if p.is_file()}


def clone(tmp: Path) -> tuple:
    """Копия каталога отчётов и CHECKPOINT. Нет боевого отчёта (генератор ещё не писал) — тест падает, а не «чинит» копию."""
    assert (REP / REPORT).exists(), "нет боевого %s: генератор ta_doc --write не запускался" % REPORT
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
    """Согласованная подмена: sha таблиц в `S.TA.eval.outputs` = sha изменённых файлов (№ 182 б); sha синтетики — в S.TA.SYN и eval."""
    j = load(ck)
    j["S.TA.eval"]["outputs"] = {n: sha_file(rep / n) for n in j["S.TA.eval"]["outputs"]}
    dump(ck, j)


def table(rep: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(rep / name, comment="#")


def dec(rep: Path) -> pd.DataFrame:
    return table(rep, "S_TA_DEC.csv").set_index("id")


def main_rows(rep: Path) -> pd.DataFrame:
    s = table(rep, "S_TA_STATS.csv")
    return s[s["kind"] == "main"].set_index("base")


def delta(rep: Path, base: str) -> float:
    t = table(rep, "S_TA_TABLE.csv").set_index("series")
    return float(t.at["S-TA", "d_%s_pct" % base])


def expected_phrase(rep: Path, base: str) -> tuple:
    """Независимо от автора: (фраза разд. 6.5, подтверждено?) по Δ, p Холма N и p SPA строки main."""
    r = main_rows(rep).loc[base]
    d = float(r["delta_pct"])
    conf = d < 0 and float(r["p_holm_N"]) < 0.05 and float(r["p_spa_c"]) < 0.05
    if d >= 0:
        return "численно не лучше %s; не подтверждено" % base, False
    return ("лучше %s; подтверждено" % base, True) if conf else ("численно лучше %s; не подтверждено" % base, False)


def strip_noise(s: str) -> str:
    return re.sub(r"\b\d{1,2}\.\d{2}\.\d{4}\b|\b\d{4}-\d\d-\d\d\b|\b\d\d:\d\d(:\d\d)?\b|\b(?=[0-9]*[a-f])[0-9a-f]{12,}\b|\bN\d+\.\d+\b|\b[VvТTZ]\d+\.\d+\b", " ", s)


def tokens(s: str) -> list:
    return [m.group() for m in NUM.finditer(strip_noise(s))]


def numbers(s: str) -> list:
    return [float(t.replace(",", ".").replace("−", "-")) for t in tokens(s)]


def flat(o) -> list:
    if isinstance(o, dict):
        return [x for v in o.values() for x in flat(v)]
    if isinstance(o, (list, tuple)):
        return [x for v in o for x in flat(v)]
    return [] if isinstance(o, bool) or not isinstance(o, (int, float)) else [float(o)]


def amd_first_line(rep: Path) -> str:
    return (rep / "AMD_REPORT.md").read_text(encoding="utf-8").split("\n")[0]


def derived(rep: Path, ck: Path) -> list:
    """Числа, которые отчёт выводит из таблиц простой арифметикой (независимый счёт): сумма вкладов 22 дат; (среднее − порог) / (sd / √R) допуска."""
    y = table(rep, "S_TA_YEARS.csv")
    top = y[(y["series"] == "S-TA") & (y["base"] == "S-RCK") & (y["kind"] == "top22")]["contrib_pct"].astype(float)
    syn = table(rep, "S_TA_SYN.csv").set_index("key")["value"].astype(float)
    k = load(ck)["S.TA.SYN"]
    out = [float(top.sum())]
    for n in ("share_1", "share_C"):
        out.append((syn["S.speed.%s.mean" % n] - k["share_min"]) / (syn["S.speed.%s.sd" % n] / k["R"] ** 0.5))
        out.append(syn["S.speed.%s.sd" % n] / k["R"] ** 0.5)
    return out


def reference(rep: Path, ck: Path) -> list:
    """Числа-источники: все S_TA_*.csv (кроме самого отчёта), первая строка AMD, ключи S.TA.*, пороги."""
    ref = list(ALLOWED)
    for p in sorted(rep.glob("S_TA_*.csv")):
        for line in p.read_text(encoding="utf-8").split("\n"):
            if line.startswith("#"):
                ref += numbers(line)
        t = pd.read_csv(p, comment="#")
        ref += flat({c: [x for x in t[c].tolist() if isinstance(x, (int, float))] for c in t.columns})
        ref += numbers(" ".join(str(x) for c in t.columns for x in t[c].tolist() if isinstance(x, str)))
    ref += numbers(amd_first_line(rep))
    ref += derived(rep, ck)
    j = load(ck)
    ref += flat({k: v for k, v in j.items() if k in ("S.TA.SYN", "S.TA.registered", "S.TA.eval")})
    return ref


def matches(tok: str, ref: list) -> bool:
    t = tok.replace(",", ".").replace("−", "-")
    dec_n = len(t.split(".")[1])
    x = float(t)
    return any(abs(round(w, dec_n) - x) < 1e-9 for v in ref for w in (v, v * 100, abs(v), abs(v) * 100))


def sections(txt: str) -> list:
    return [(p.split("\n", 1)[0].lower(), p) for p in re.split(r"(?m)^(?=#{2,3} )", txt) if p.startswith("##")]
