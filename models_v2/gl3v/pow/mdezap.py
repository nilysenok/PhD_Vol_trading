"""Р7-POW: записка о мощности критерия R1/R2 на dev по горизонтам. CLI: `--write` | `--check` (пересчёт и сверка, ничего не пишет); иное — rc 2 до любой работы.

Выходы: `docs/otchety/gl3v/T4/MOSHCHNOST.md`, `MOSHCHNOST.csv`. Диагностика сохранённых dev-рядов (t⁺ ≤ 2021-12-31), не регистрация и не выбор, full не читается.
Запись расчёта (sha кода, sha входов, время) — в конце MD; `--check` берёт sha и время оттуда, а не из живого кода (№ 230 а), и отказывает, если входы изменились.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from ..stat.csvio import to_text  # noqa: E402
from . import cards, mde  # noqa: E402
from . import dpair as data  # noqa: E402

OUT_DIR = data.ROOT / "docs/otchety/gl3v/T4"
MD, CSV = OUT_DIR / "MOSHCHNOST.md", OUT_DIR / "MOSHCHNOST.csv"
HS = (1, 5, 22)
EFFECTS = (0.5, 1.0, 2.0, 3.0)                                       # истинный эффект, % М17 базы, для таблицы вероятности пройти (г)
LGB_CHAIN = (("S1a.r2", "S2a"), ("S2a", "S2c"), ("S2a", "S5a"), ("S5a", "S5b"), ("S1a.r2", "K1"))
XGB_CHAIN = (("T2-X1a", "T2-X1d"), ("T2-X1d", "T2-X2a"), ("T2-X2a", "T2-X2b"), ("T2-X2b", "T2-X3c"), ("T2-X3c", "T2-X4a"))
FAMILY = {"hyb": "гибрид (R1, STAT_CARD)", "lgb": "LightGBM (R2)", "xgb": "XGBoost (A5)"}
COLS = ["section", "h", "family", "role", "pair", "rule", "T", "lag", "n_rows", "m17_base", "effect_pct", "sd_pct", "var_pct2", "se_pct", "t", "p1", "mde50_pct", "mde80_pct",
        "n_eff", "share_2020_pct", "dates_2020", "pw_0_5", "pw_1", "pw_2", "pw_3",
        "cycle", "stage", "exp_lo", "exp_hi", "exp_mid", "mde_card", "below_mid", "below_hi", "mde_ref80", "below_mid_ref", "source",
        "n_stages", "n_numeric", "n_none", "n_below_mid", "n_below_hi", "n_below_mid_ref", "note"]
CODE_FILES = ("mde.py", "dpair.py", "cards.py", "mdezap.py")


def pair_row(P: dict, h: int, rule: str, family: str, role: str) -> dict:
    """Строка мощности пары: показатели `mde.analyse`, пересчитанные в % М17 базы, и вероятность пройти (г) при заданных истинных эффектах."""
    r = mde.analyse(P["x"], P["dates"], h, rule)
    b = P["m17_base"]
    pct = lambda v: 100.0 * v / b                                    # noqa: E731
    row = {"section": "mde" if role in ("main", "typical") else "chain", "h": h, "family": family, "role": role, "pair": P["label"], "rule": rule,
           "T": r["T"], "lag": r["lag"], "n_rows": P["n_rows"], "m17_base": b, "effect_pct": pct(r["mean"]), "sd_pct": pct(r["sd"]), "se_pct": pct(r["se"]),
           "t": r["t"], "var_pct2": pct(r["sd"]) ** 2, "p1": r["p1"], "mde50_pct": pct(r["mde50"]), "mde80_pct": pct(r["mde80"]), "n_eff": r["n_eff"], "share_2020_pct": 100.0 * r["share_2020"],
           "dates_2020": r["dates_2020"]}
    for k, e in zip(("pw_0_5", "pw_1", "pw_2", "pw_3"), EFFECTS):
        row[k] = mde.pass_prob(e / 100.0 * b, r["se"], r["crit"], r["hln"])
    return row


def gbm_chain(family: str, h: int) -> tuple[list, list]:
    """Строки пар цепочки семейства на горизонте h; вырожденные (ряды тождественны) — в список пропусков (пара, причина)."""
    rows, skipped = [], []
    for b, a in (LGB_CHAIN if family == "lgb" else XGB_CHAIN):
        try:
            P = data.gbm_pair(family, b, a, h)
            rows.append((pair_row(P, h, "nw", family, "chain"), P["inputs"]))
        except ValueError as e:
            skipped.append((f"{a} против {b}", str(e)))
    return rows, skipped


def typical(rows: list) -> int:
    """Индекс пары с медианным MDE50 (при чётном числе — нижняя из двух средних); правило объявлено до счёта."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["mde50_pct"])
    return order[(len(order) - 1) // 2]


def compute() -> tuple[list, dict, dict]:
    """Все строки таблицы мощности, пропуски цепочек и словарь sha входов. Строки ступеней добавляются отдельно (`stage_rows`)."""
    out, skips, inputs = [], {}, {}
    for h in HS:
        P = data.hybrid_pair(h)
        out.append(pair_row(P, h, "r1", "hyb", "main"))
        inputs |= P["inputs"]
        for fam in ("lgb", "xgb"):
            rows, sk = gbm_chain(fam, h)
            ti = typical([r for r, _ in rows])
            for i, (r, ins) in enumerate(rows):
                inputs |= ins
                out.append(dict(r, section="chain", role="chain", note="типичная (медиана MDE50)" if i == ti else ""))
            out.append(dict(rows[ti][0], section="mde", role="typical", note=f"медиана MDE50 по {len(rows)} парам цепочки"))
            skips[(fam, h)] = sk
    return out, skips, inputs


def stage_rows(ref80: dict) -> tuple[list, list]:
    """Строки ступеней циклов C1–C12 и итоги по h; `ref80[h]` — MDE80 пары «гибрид против B0» горизонта (однородный ориентир)."""
    rows = []
    for r in cards.rows():
        rr = dict(r, section="stupen", family="hyb", mde_ref80=ref80[r["h"]])
        rr["below_mid_ref"] = None if r["exp_mid"] is None else r["exp_mid"] < ref80[r["h"]]
        rows.append(rr)
    tot = []
    for h in HS:
        s = [r for r in rows if r["h"] == h]
        num = [r for r in s if r["exp_mid"] is not None]
        tot.append({"section": "itog", "h": h, "family": "hyb", "n_stages": len(s), "n_numeric": len(num), "n_none": len(s) - len(num),
                    "n_below_mid": sum(r["below_mid"] for r in num), "n_below_hi": sum(r["below_hi"] for r in num),
                    "n_below_mid_ref": sum(r["below_mid_ref"] for r in num), "mde_ref80": ref80[h]})
    return rows, tot


def fmt(x, nd=2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def verdict(h: int, main: dict, ty: dict, xg: dict, it: dict, med: float) -> str:
    """Вывод одной фразой на горизонт: числа берутся из таблиц, формулировка — шаблон."""
    return (f"**h{h}.** R1 (г) на dev пропускает ступень гибрида с вероятностью 0,5 при эффекте {fmt(main['mde50_pct'])} % М17 и с вероятностью 0,8 при {fmt(main['mde80_pct'])} % "
            f"(эффект 0,5 % / 1 % — с вероятностью {fmt(main['pw_0_5'])} / {fmt(main['pw_1'])}); для типичной ступени LightGBM / XGBoost эти пороги — {fmt(ty['mde50_pct'], 1)} % / "
            f"{fmt(xg['mde50_pct'], 1)} % и {fmt(ty['mde80_pct'], 1)} % / {fmt(xg['mde80_pct'], 1)} %; у {it['n_below_mid']} из {it['n_numeric']} ступеней циклов C5–C12 "
            f"с записанным ожиданием (медиана ожидания {fmt(med)} %) середина ожидания ниже MDE их карточки.")


def tbl(rows: list, head: list, key) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(key(r)) + " |" for r in rows]
    return "\n".join(out)


def render_md(res: list, skips: dict, stg: list, tot: list, rec: dict) -> str:
    main = {r["h"]: r for r in res if r["section"] == "mde" and r["role"] == "main"}
    typ = {(r["family"], r["h"]): r for r in res if r["section"] == "mde" and r["role"] == "typical"}
    chain = [r for r in res if r["section"] == "chain"]
    it = {r["h"]: r for r in tot}
    p: list[str] = []
    p.append("# Записка о мощности критерия R1/R2 на dev по горизонтам (Р7-POW)\n")
    p.append(f"Статус: **диагностика сохранённых рядов на dev (t⁺ ≤ 31.12.2021)**, не регистрация и не выбор; в реестр ничего не пишется; full не читался. "
             f"Выбор и счёт на одном dev, честной половины нет: числа — потолок/просмотр. Генератор — `python3 -m models_v2.gl3v.pow.mdezap --write | --check`; "
             f"sha кода, sha входов и время — из записи расчёта в конце файла. Таблица — `MOSHCHNOST.csv`.\n")
    p.append("## Вывод по горизонтам\n")
    for h in HS:
        med = float(np.median([r["exp_mid"] for r in stg if r["h"] == h and r["exp_mid"] is not None]))
        p.append(verdict(h, main[h], typ[("lgb", h)], typ[("xgb", h)], it[h], med) + "\n")
    c22 = [r["mde80_pct"] for r in chain if r["h"] == 22]
    p.append("Что из этого следует для отбора: ступень, чей ожидаемый эффект ниже MDE(0,5) своего горизонта, проходит (г) менее чем в половине случаев даже при истинном эффекте; "
             "см. таблицу вероятностей и итоги по ступеням ниже. Оговорка: MDE пропорционален размеру изменения прогноза (σ ряда разностей). У ступеней-смесей гибрида на h22 "
             f"MDE(0,8) около {fmt(main[22]['mde80_pct'], 1)} %, у пар замены канала LightGBM / XGBoost на h22 — {fmt(min(c22), 1)}…{fmt(max(c22), 1)} % (раздел 3): "
             "оценка аналитика «14–31 %» относится ко второму типу пар.\n")
    p.append("## 1. Основные пары (α = 0,10 односторонне)\n")
    p.append(tbl([main[h] for h in HS] + [typ[(f, h)] for h in HS for f in ("lgb", "xgb")],
                 ["h", "семейство", "пара", "правило", "T", "лаг", "эффект, %", "σ ряда, %", "SE, %", "p (г)", "MDE 0,5, %", "MDE 0,8, %", "n_eff", "доля дисп. 2020-02…04, %"],
                 lambda r: [str(r["h"]), FAMILY[r["family"]], r["pair"], "STAT_CARD, лаг h−1+⌈4(T/100)^2/9⌉, HLN, t(T−1)" if r["rule"] == "r1" else "лаг max(h−1,1), N(0,1)",
                            str(r["T"]), str(r["lag"]), fmt(r["effect_pct"]), fmt(r["sd_pct"], 1), fmt(r["se_pct"]), fmt(r["p1"], 3), fmt(r["mde50_pct"]),
                            fmt(r["mde80_pct"]), fmt(r["n_eff"], 0), fmt(r["share_2020_pct"], 1)]) + "\n")
    p.append("Проценты — от М17 базы пары (σ ряда — стандартное отклонение дневной разности потерь). Эффект и p — фактические значения пары на dev (сверка с отчётами C9/C10 — "
             "тесты `test_gl3v_pow_repro.py`). MDE(0,5) = c·SE/f, MDE(0,8) = (c + 0,8416)·SE/f; c — критическое значение правила, f — множитель HLN (1 у R2/A5). "
             "SE оценён по самой паре (post hoc, при её фактическом дифференциале): это свойство пары на dev, а не априорная мощность. Дат весны 2020 (2020-02-01…2020-04-30) — "
             f"{main[1]['dates_2020']} из {main[22]['T']}…{main[1]['T']} дат, около 5 % выборки.\n")
    p.append("## 2. Вероятность пройти (г) при истинном эффекте (пары таблицы 1)\n")
    p.append(tbl([main[h] for h in HS] + [typ[(f, h)] for h in HS for f in ("lgb", "xgb")], ["h", "семейство", "0,5 %", "1 %", "2 %", "3 %"],
                 lambda r: [str(r["h"]), FAMILY[r["family"]]] + [fmt(r[k], 2) for k in ("pw_0_5", "pw_1", "pw_2", "pw_3")]) + "\n")
    p.append("Вероятность = Φ(эффект·f/SE − c) — вероятность p < 0,10 при заданном истинном среднем. Условие (а) R1 (≥ 0,5 %) и остальные условия (б)–(е) дополнительно сужают принятие.\n")
    p.append("## 3. Цепочки ступеней LightGBM и XGBoost: разброс MDE по парам\n")
    p.append("Пары объявлены до счёта (цепочка ступеней карточек T3/T2, три зерна 42–44, потери усреднены по зёрнам; ступени с вырожденной разностью отброшены). "
             "«Типичная» — пара с медианным MDE(0,5) по цепочке.\n")
    p.append(tbl(chain, ["h", "семейство", "пара", "эффект, %", "σ ряда, %", "SE, %", "MDE 0,5, %", "MDE 0,8, %", "n_eff", "типичная"],
                 lambda r: [str(r["h"]), FAMILY[r["family"]], r["pair"], fmt(r["effect_pct"]), fmt(r["sd_pct"], 1), fmt(r["se_pct"]), fmt(r["mde50_pct"]), fmt(r["mde80_pct"]),
                            fmt(r["n_eff"], 0), "да" if r["note"] else ""]) + "\n")
    sk = [f"h{h} {FAMILY[f]}: {a} — {why}" for (f, h), lst in skips.items() for a, why in lst]
    if sk:
        p.append("Пропущено (ряды тождественны): " + "; ".join(sk) + ".\n")
    p.append("MDE растёт пропорционально размеру изменения прогноза: у «гладких» ступеней (смесь рядов, малая поправка) σ ряда единицы процентов и MDE около 1 %, у замены канала — "
             "десятки процентов. Поэтому один MDE на горизонт не определён; для гибридных пар «действующий F против B0» (таблица 1) он ниже, чем у пар моделей. "
             "На h22 число независимых наблюдений n_eff на порядок меньше, чем на h1: длинное перекрытие горизонта (лаг HAC 21–29 сессий).\n")
    p.append("## 4. Ступени циклов C1–C12: ожидаемый эффект и MDE\n")
    p.append(tbl([it[h] for h in HS], ["h", "ступеней (кандидаты R1)", "с числом ожидания", "«нет» (числа в карточке нет)", "середина ожидания < MDE карточки",
                                      "верхняя граница < MDE карточки", "середина < MDE пары F против B0 (ориентир)", "MDE 0,8 пары F против B0, %"],
                 lambda r: [str(r["h"]), str(r["n_stages"]), str(r["n_numeric"]), str(r["n_none"]), str(r["n_below_mid"]), str(r["n_below_hi"]), str(r["n_below_mid_ref"]),
                            fmt(r["mde_ref80"])]) + "\n")
    p.append("Определения. Ожидаемый эффект — диапазон «ожидаемый Δ» карточки, % к базе слота, плюс — лучше; MDE — как напечатано в карточке (0,8, α 0,10 односторонне; "
             "при нескольких MDE цикла взят меньший — консервативно для вывода «ниже MDE»). «Ниже»: середина диапазона < MDE (строгий вариант — верхняя граница < MDE). "
             "Ориентир — MDE(0,8) пары «действующий гибрид против B0» из таблицы 1: одинаков для всех ступеней горизонта и считан здесь, а не взят из карточки. "
             "Циклы C1–C4: числа ожидания в карточках нет — «нет». В перечень входят ступени-кандидаты R1; контроли, простые версии и K1/K1p (не регистрировались по (111)) не входят; "
             "гипотезы, снятые до регистрации (C10 h5, C11 h5 F5L, V2 h22), тоже не входят. Построчно — в `MOSHCHNOST.csv`, раздел `stupen`, строка и цитата карточки сверены "
             "кодом (`cards.py`).\n")
    nz = [r for r in stg if r["exp_mid"] is not None and r["below_mid"]]
    p.append(f"Из {sum(1 for r in stg if r['exp_mid'] is not None)} ступеней с числом ожидания середина ниже MDE карточки у {len(nz)}; на каждом горизонте ступени с ожиданием выше "
             "MDE — единицы: " + "; ".join(f"h{h}: " + (", ".join(f"C{r['cycle']} {r['stage']}" for r in stg if r["h"] == h and r["exp_mid"] is not None and not r["below_mid"]) or "нет") for h in HS) + ".\n")
    p.append("## Запись расчёта\n")
    p.append("```json\n" + json.dumps(rec, ensure_ascii=False, indent=1, sort_keys=True) + "\n```\n")
    return "\n".join(p)


def code_sha() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()


def inputs_digest(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def build(rec: dict | None) -> tuple[str, str, dict]:
    """(CSV, MD, запись). `rec` — запись прежнего расчёта (для `--check`): sha кода и время берутся из неё; входы сверяются."""
    res, skips, inputs = compute()
    inputs |= cards.sha_cards()
    dig = inputs_digest(inputs)
    if rec is not None and rec["inputs_sha256"] != dig:
        raise SystemExit("ОТКАЗ: входы изменились с момента записи расчёта (sha входов не совпал)")
    ref80 = {r["h"]: r["mde80_pct"] for r in res if r["section"] == "mde" and r["role"] == "main"}
    stg, tot = stage_rows(ref80)
    new = {"code_sha256": code_sha(), "time": datetime.now().isoformat(timespec="seconds"), "inputs_sha256": dig, "n_inputs": len(inputs), "alpha": mde.ALPHA, "seeds": list(data.SEEDS)}
    rec = rec if rec is not None else new
    rows = [r for r in res if r["section"] in ("mde", "chain")] + stg + tot
    return to_text(rows, COLS), render_md(res, skips, stg, tot, rec), rec


def parse_record(md_text: str) -> dict:
    m = re.search(r"## Запись расчёта\n\n```json\n(.*?)\n```", md_text, re.S)
    if not m:
        raise SystemExit("ОТКАЗ: в MOSHCHNOST.md нет записи расчёта; нужен `--write`")
    return json.loads(m.group(1))


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: pow.mdezap --write | --check", file=sys.stderr)
        return 2
    if argv[0] == "--write":
        csv_t, md_t, _ = build(None)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        CSV.write_text(csv_t, encoding="utf-8")
        MD.write_text(md_t, encoding="utf-8")
        print(f"записано {CSV.name}, {MD.name}")
        return 0
    if not (MD.exists() and CSV.exists()):
        print("ОТКАЗ: нет MOSHCHNOST.md / MOSHCHNOST.csv; нужен `--write`")
        return 1
    csv_t, md_t, _ = build(parse_record(MD.read_text(encoding="utf-8")))
    same = CSV.read_text(encoding="utf-8") == csv_t and MD.read_text(encoding="utf-8") == md_t
    print("OK: MOSHCHNOST.* совпадают с пересчётом" if same else "ОТКАЗ: MOSHCHNOST.* расходятся с пересчётом")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
