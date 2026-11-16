"""W2-G: разложение «порядок × перенос», две версии контроля и p по перестановкам (карточка `docs/otchety/harj_struct/W2/G/CARD.md`, разд. «Критерии», «Перестановки»). Справочно: Холм, SPA, интервалы — только единый оценщик `w1_eval --wave W2`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение. Потери — `w1_eval_tab.losses` (одна реализация); QLIKE — среднее дневных потерь на 2198 датах без обрезки; Δ в % QLIKE базы, минус — лучше.
Строки: эффекты клеток (а) фиксированные θ и (б) сопоставимое переобучение, взаимодействие I = 100·(Q₁₁ − Q₁₀ − Q₀₁ + Q₀₀)/Q₀₀; архивные сравнения W1-A1b, W1-A1a; Δ к W1-A; разложение Δ(11 к S-RCK) двумя путями в базе S-RCK (сумма = Δ, допуск 1e-12, иначе отказ);
p_perm = (1 + #{Q_j ≤ Q_упор})/(P + 1) и квантили 5/50/95 % распределения; j = 0 распределения = зарегистрированный ряд побитно (иначе отказ); W2-G1 = W1-A1 побитно (иначе отказ).
Выход: `docs/otchety/harj_struct/W2/G/DEC.csv` (шапка `#`: версия wg-dec-1, статус, sha входов). `--check` — только чтение: пересчёт и сравнение с файлом.
Запуск (после счёта): python3 -W ignore -m models_v2.s18.wg_dec --write | --check | --print"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import wg_perm as GP
from models_v2.s18 import wg_walk as GW

ROOT = GW.WD.ROOT
V, STATUS = "wg-dec-1", "посчитано, предварительно"
OUT = ROOT / "docs/otchety/harj_struct/W2/G/DEC.csv"
W1 = ROOT / "data/regen/harj_struct/W1/A"
RCK = GW.WW.RCK
CELL = {"11": "W2-G1", "00": "W2-G1a", "10": "W2-G1b", "01": "W2-G1c", "r01": "W2-G1d", "r10": "W2-G1e", "r00": "W2-G1f"}
PERM_OF = {"c01": ("W2-G1c", "W2-G1"), "c00": ("W2-G1a", "W2-G1b"), "r01": ("W2-G1d", "W2-G1"), "r00": ("W2-G1f", "W2-G1e")}   # вид: (зарегистрированный j = 0, упорядоченный двойник)
TOL = 1e-12


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load() -> dict:
    rk = pd.read_parquet(RCK)
    files = {i: GW.OUT_DIR / (i + ".parquet") for i in GW.IDS}
    files.update({"W1-A1a": W1 / "W1-A1a.parquet", "W1-A1b": W1 / "W1-A1b.parquet"})
    F = {"S-RCK": rk["F"].to_numpy(float)}
    for i, p in files.items():
        a = pd.read_parquet(p)
        if not (len(a) == len(rk) and np.array_equal(a["rv"].to_numpy(float), rk["rv"].to_numpy(float)) and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all()):
            raise SystemExit("%s: даты или rv ≠ rck.parquet — отказ" % i)
        F[i] = a["F"].to_numpy(float)
    if GW.OUT_DIR.joinpath("W2-G1.parquet").read_bytes() != GW.W1A1.read_bytes():
        raise SystemExit("W2-G1 ≠ W1-A1 побитно — отказ")
    perm = {}
    for k, (reg, _) in PERM_OF.items():
        _, P = GP.SETS["a" if k[0] == "c" else "b"]
        fs = [GP.path_of(k, j) for j in range(P)]
        have = [p for p in fs if p.exists()]
        perm[k] = np.array([pd.read_parquet(p, columns=["F"])["F"].to_numpy(float) for p in have])
        if have and not np.array_equal(perm[k][0], F[reg]):
            raise SystemExit("перестановка %s j = 0 ≠ %s побитно — отказ" % (k, reg))
        perm[k + "_n"] = (len(have), P)
    ins = {str(p.relative_to(ROOT)): _sha(p) for p in list(files.values()) + [RCK]}
    return dict(rv=rk["rv"].to_numpy(float), F=F, perm=perm, inputs=ins)


def compute(inp: dict) -> pd.DataFrame:
    rv, F = inp["rv"], inp["F"]
    q = {k: float(v.mean()) for k, v in T.losses(rv, F).items()}
    c = {k: q[v] for k, v in CELL.items()}
    rows = []

    def add(kind, name, val, base, note=""):
        rows.append(dict(kind=kind, name=name, value_pct=val, base=base, note=note))

    def d(a, b):
        return 100.0 * (a - b) / b
    for k, v in sorted(q.items()):
        add("qlike", k, v, "", "QLIKE (не %)")
    for pre, s in (("(а) фиксированные θ", ("11", "10", "01", "00")), ("(б) сопоставимое переобучение", ("11", "r10", "r01", "r00"))):
        q11, q10, q01, q00 = (c[x] for x in s)
        add("effect", pre + ": порядок при переносе (11 к 01)", d(q11, q01), CELL[s[2]])
        add("effect", pre + ": порядок при сбросе (10 к 00)", d(q10, q00), CELL[s[3]])
        add("effect", pre + ": перенос при порядке (11 к 10)", d(q11, q10), CELL[s[1]])
        add("effect", pre + ": перенос без порядка (01 к 00)", d(q01, q00), CELL[s[3]])
        add("effect", pre + ": совместный (11 к 00)", d(q11, q00), CELL[s[3]])
        add("effect", pre + ": взаимодействие I", 100.0 * (q11 - q10 - q01 + q00) / q00, CELL[s[3]], "минус — синергия; I = J11 − a − b")
    add("archive", "W1: порядок против W1-A1b (полное переобучение, φ = 0,999)", d(c["11"], q["W1-A1b"]), "W1-A1b", "вырожденный контроль W1")
    add("archive", "цена вырожденного переобучения: W1-A1b к 01 (та же π⁰)", d(q["W1-A1b"], c["01"]), CELL["01"])
    add("archive", "фильтр без порядка и переноса к статическому корню: 00 к W1-A1a", d(c["00"], q["W1-A1a"]), "W1-A1a")
    add("archive", "то же после переобучения: W2-G1f к W1-A1a", d(c["r00"], q["W1-A1a"]), "W1-A1a")
    for i in GW.IDS[1:]:
        add("w1a", "%s к W1-A (0,213957)" % i, d(q[i], q["W2-G1"]), "W2-G1 = W1-A1")
    sr = q["S-RCK"]
    path = {"A": [("статический масштаб: W1-A1a к S-RCK", q["W1-A1a"], sr), ("фильтр без порядка и переноса: 00 к W1-A1a", c["00"], q["W1-A1a"]),
                  ("порядок при сбросе: 10 к 00", c["10"], c["00"]), ("перенос при порядке: 11 к 10", c["11"], c["10"])],
            "B": [("статический масштаб: W1-A1a к S-RCK", q["W1-A1a"], sr), ("фильтр без порядка и переноса: 00 к W1-A1a", c["00"], q["W1-A1a"]),
                  ("перенос без порядка: 01 к 00", c["01"], c["00"]), ("порядок при переносе: 11 к 01", c["11"], c["01"])]}
    tot = 100.0 * (c["11"] - sr) / sr
    for pth, terms in path.items():
        s = 0.0
        for nm, a, b in terms:
            v = 100.0 * (a - b) / sr
            s += v
            add("decomp_" + pth, nm, v, "S-RCK", "в % QLIKE S-RCK")
        if abs(s - tot) > TOL:
            raise SystemExit("разложение %s: Σ %.15g ≠ Δ %.15g — отказ" % (pth, s, tot))
        add("decomp_" + pth, "Σ = Δ(11 к S-RCK)", s, "S-RCK", "тождество, допуск 1e-12")
    for k, (reg, twin) in PERM_OF.items():
        n, P = inp["perm"][k + "_n"]
        if n == 0:
            add("perm", "%s: распределение" % k, np.nan, twin, "нет данных (0 из %d)" % P)
            continue
        qj = T.losses(rv, {j: f for j, f in enumerate(inp["perm"][k])})
        qj = np.array([float(qj[j].mean()) for j in range(n)])
        p = (1 + int((qj <= q[twin]).sum())) / (n + 1)
        note = "полно" if n == P else "НЕПОЛНО %d из %d" % (n, P)
        add("perm", "%s: p_perm (упорядоченный %s лучше распределения)" % (k, twin), p, twin, note)
        add("perm", "%s: порядок против среднего распределения (%s к средней Q_j)" % (k, twin), d(q[twin], float(qj.mean())), "среднее Q_j", note)
        for qq in (5, 50, 95):
            add("perm", "%s: квантиль %d %% Δ(Q_j к S-RCK)" % (k, qq), float(np.percentile(100.0 * (qj - sr) / sr, qq)), "S-RCK", note)
        add("perm", "%s: Δ(%s к S-RCK)" % (k, twin), d(q[twin], sr), "S-RCK", note)
    return pd.DataFrame(rows)


def text(t: pd.DataFrame, inp: dict) -> str:
    h = "# %s · статус: %s · команда G · DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение; справочно, критериев не получает\n# входы sha256: %s\n" % (
        V, STATUS, "; ".join("%s=%s" % kv for kv in sorted(inp["inputs"].items())))
    return h + t.to_csv(index=False, lineterminator="\n", float_format="%.12g")


def main(argv) -> int:
    from models_v2.s18 import w1_reg
    w1_reg.require("G", "W2-G1")          # цели t⁺ читаются только после регистрации
    if "--write" in argv:
        inp = load()
        s = text(compute(inp), inp)
        tmp = OUT.with_name(OUT.name + ".tmp")
        tmp.write_text(s, encoding="utf-8")
        tmp.replace(OUT)
        print("записано %s" % OUT)
        return 0
    inp = load()
    t = compute(inp)
    if "--check" in argv:
        ok = OUT.exists() and OUT.read_text(encoding="utf-8") == text(t, inp)
        print("wg_dec --check: %s" % ("ok" if ok else "FAIL (файл ≠ пересчёту)"))
        return 0 if ok else 1
    print(t.to_string(index=False, float_format=lambda v: "%.4f" % v))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
