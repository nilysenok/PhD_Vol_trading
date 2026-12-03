"""Выходы расчётчика лестницы XG5: `STUPENI.csv`, `RESHENIE.csv`, `GODA_BUMAGI.csv`, `REZULTAT.md`, `MANIFEST.json` в `docs/plany/lestnicy/XG5/rezultat/`. Все числа берутся из `ROWS.json` (кадр расчёта) и `CONTROL.json`;
текст не содержит чисел, вписанных вручную (№ 125, № 140). `check` только читает (№ 123): пересчитывает строки из рядов, сверяет с `ROWS.json` и пересобирает выходы из него (счётчики реестра — снимок при записи, № 178, № 215)."""
from __future__ import annotations

import csv
import io
import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import calc as kcalc

from . import decide, frames, run, series as SR, spec as S

YN = {True: "да", False: "нет", None: "не считалась"}
TP_END = pd.Timestamp(f"{S.LAST_YEAR}-12-31")  # граница окна full по дате цели; в выпуске R14 окно full — по дате прогноза (поправка 2026)
POP = "POPRAVKA_2026.md"
OKNO = "docs/otchety/gl3v/METOD/OKNO_FULL.md"
P1 = ("«Окно full: оставить «по дате прогноза», таблицы не пересчитывать. В методологии записать, что цели последних прогнозов 2025 года уходят в январь 2026; "
      "сдвиг при обрезке по дате цели 0,0001–0,0004. Подтверди, что самая поздняя дата цели в full раньше 02.03.2026.»")
P4 = "«XGBoost h5: принять XL6·К1 при следующей заморозке, после закрытия замечания проверяющего.»"
CAP = "Критерий В2 действует; В1 и В3 — справочно, на выбор не влияют."


def _r(x, n=4):
    return "" if x is None else f"{x:.{n}f}".replace(".", ",")


def flags(row: dict) -> dict:
    return decide.b2_flags(row)


def stupeni_csv(dev: dict, full: dict) -> str:
    cols = ["ступень", "id", "входов", "параметров_L_потолок", "оценок_E_dev", "переоценка_лет", "зёрен", "d", "w", "m", "J", "J_точный_вход_jump", "М17_dev", "М17_full", "запас_к_цели_%", "потеря_dev_к_K2_%",
            "бумаг_потеря<=1,0_из_17", "порог_бумаг>=14_прошла", "лет_потеря<=1,0_из_5", "порог_лет>=4_прошла", "кризис_2020-02..04_к_K2_%", "порог_кризис<=1,0_прошла",
            "ворота_full_прошла", "В2_прошла_все_четыре", "допущена_к_выбору", "В1_справочно_прошла", "В3_справочно_прошла", "макс_бумага_к_K2_%", "макс_год_к_K2_%", "потеря_dev_к_D1_%"]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(cols)
    tgt = S.target()
    for i in sorted(dev, key=lambda i: (list(S.STEPS).index(i.split(".")[2]), i)):
        r = dict(dev[i], m17_full=(full.get(i) or {}).get("m17_full"))
        f = flags(r)
        m = r["m17_full"]
        shown = S.UPR8_ID[r["step"]] + "·" + r["variant"] if S.STEPS[r["step"]].existing and r["variant"] == S.K1 else i  # К1 у I4, I5 — записанные ряды UPR8
        w.writerow([r["step"], shown, r["n_inputs"], r["L"], r["E"], r["refit"], r["seeds"], r["d"], r["w"], r["m"], r["J"], r["J_strict"], _r(r["m17_dev"]), _r(m), _r(None if m is None else 100 * (tgt - m) / tgt, 1),
                    _r(r["loss_pct"], 3), r["tickers_ok"], YN[f["tickers"]], r["years_ok"], YN[f["years"]], _r(r["crisis"], 3), YN[f["crisis"]], YN[f["gate"]],
                    YN[decide.b2_pass(r)] if r["admitted"] else "нет (контроль)", YN[r["admitted"]], YN[decide.b1_pass(r)] if m is not None else "не считалась",
                    YN[decide.b3_row(r)] if m is not None else "не считалась", _r(r["max_ticker"], 3), _r(r["max_year"], 3), _r(r["d1"]["loss_pct"], 3)])
    return out.getvalue()


def goda_csv(dev: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["id", "опора", "разрез", "ключ", "потеря_dev_%"])
    for i in sorted(dev):
        for ref, key in (("K2", None), ("D1", "d1")):
            m = dev[i] if key is None else dev[i][key]
            for cut in ("years", "tickers"):
                for k, v in sorted(m[cut].items()):
                    w.writerow([i, ref, "год" if cut == "years" else "бумага", k, _r(v, 4)])
    return out.getvalue()


def selection(dev: dict, full: dict) -> tuple:
    order = [S.rid(k, v) for k, v in S.ladder()]
    rows = {i: dict(dev[i], m17_full=full[i]["m17_full"]) for i in order if i in full}
    return order, rows, decide.select(order, rows)


def reject_below(order: list, rows: dict, upto: str | None) -> list:
    out = []
    for i in order:
        if i == upto or i not in rows:
            break
        out.append(f"{i}: " + "; ".join(decide.reasons(rows[i])))
    return out


def reshenie_csv(dev: dict, full: dict) -> str:
    order, rows, sel = selection(dev, full)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["критерий", "статус", "выбрана", "М17_dev", "М17_full", "запас_к_цели_%", "отвергнуты_нижние (по В2: условия, которые не прошли)"])
    tgt = S.target()
    for c, status in (("B2", "выбор (действует)"), ("B1", "справочно, на выбор не влияет"), ("B3", "справочно, на выбор не влияет")):
        i = sel[c]
        r = rows.get(i) if i else None
        w.writerow([c, status, i or "нет", _r(r and r["m17_dev"]), _r(r and r["m17_full"]), _r(r and 100 * (tgt - r["m17_full"]) / tgt, 1), " | ".join(reject_below(order, rows, i)) if c == "B2" else ""])
    return out.getvalue()


def md(state: dict, ctl: dict) -> str:
    dev, full = state["dev"], state["full"]
    order, rows, sel = selection(dev, full)
    tgt, g = S.target(), S.gate()
    r = rows[sel["B2"]] if sel["B2"] else None
    head = (f"Выбрано по В2: {sel['B2']} — М17 full {_r(r['m17_full'])} (М17 dev {_r(r['m17_dev'])}, запас к цели {_r(100 * (tgt - r['m17_full']) / tgt, 1)} %; цель {_r(tgt, 3)}, ворота ≤ {_r(g)})"
            if r else "По В2 не выбрано ни одной ступени")
    reg = state["registry"]
    ln = [head, "", CAP, "", "## Что выбрано и что отвергнуто ниже (В2)", ""]
    ln += [f"- {x}" for x in reject_below(order, rows, sel["B2"])] or ["- ниже выбранной допущенных ступеней нет"]
    ln += ["", "## Справочно (на выбор не влияют)", ""] + [f"- {c}: {sel[c] or 'нет'}" for c in ("B1", "B3")]
    ln += ["", "## Контроль воспроизведения", ""] + [f"- {k}: {v}" for k, v in sorted(ctl.items())]
    ln += ["", "## Что не сделано", "", "- XL1, XL2 (контроль, без скачка): full не считался (карточка, разд. 6); в выбор не входят.",
           f"- I4: full {'посчитан' if S.rid('I4', S.K1) in full else 'не считался (ниже I4 нашлась прошедшая по всем трём критериям)'}.",
           "- Независимая проверка принятой ступени (раздел П) — отдельный исполнитель; здесь не выполнялась.", "- XGBoost h1 и h22 — второй круг."]
    strict = decide.select(order, {i: {**x, "admitted": bool(x["J_strict"])} for i, x in rows.items()})
    ln += ["", "## Отступления", "",
           "- «Скачок» у бустингов (карточка: условие HAR-J к ним не относится; I4 без скачка — контроль) понят как любой вход семейства jump* на каждой модели каждого зерна. "
           f"Если требовать точный вход `jump` (у I4, I5 на части якорей зёрен 43, 44 выбраны jump_lag1, jump_lag22): выбор по В2 был бы {strict['B2'] or 'нет'}, В1 {strict['B1'] or 'нет'}, В3 {strict['B3'] or 'нет'}.",
           "- id регистрации — с кириллической «К» (К0, К1), как в карточке; пары (id, h = 5) под префиксом LAD.XG5.",
           "- Матрица признаков общего загрузчика (`t2s5.calc.make_ctx`, scope full) содержит строки до 2026-01; в обучение и тест они не входят (годы теста ≤ 2025, обучение t⁺ ≤ 31.12 года якоря − 1; тест `test_no_2026_in_series`).",
           "- В таблицу STUPENI.csv добавлены столбцы «параметров» = потолок листьев L (2 × число деревьев) и E оценок по ключу карточки; GODA_BUMAGI.csv и MANIFEST.json — по разд. 9 карточки."]
    ln += ["", "## sha и реестр", "", f"- sha кода: {state['code_sha']}", f"- sha карточки: {state['card_sha']}", f"- sha входов: {state['inputs_sha']}",
           f"- обучений: dev {state['runs']['dev']}, full-добавка {state['runs']['full']}",
           f"- реестр, строки LAD.XG5 до: {reg['mine_before']}; после: reg {reg['reg']}, res {reg['res']}; N программы (снимок при записи): {reg['n_program']}"]
    return "\n".join(ln) + "\n"


def snapshot() -> dict:
    rows = [r for r in reestr.read(SR.REG) if r["id"].startswith(S.PFX + ".")]
    return {"mine_before": json.loads((S.REZ / "REG_BEFORE.json").read_text())["mine"], "reg":sum(r["kind"] == "reg" for r in rows), "res": sum(r["kind"] == "res" for r in rows), "n_program": reestr.n_program(SR.REG)}


def outputs(state: dict, ctl: dict) -> dict:
    d, f = state["dev"], state["full"]
    man = {"status": "разработка, dev; full — только ворота", "code_sha": state["code_sha"], "card_sha": state["card_sha"], "inputs_sha": state["inputs_sha"], "registry": state["registry"]}
    return {"STUPENI.csv": stupeni_csv(d, f), "RESHENIE.csv": reshenie_csv(d, f), "GODA_BUMAGI.csv": goda_csv(d), "REZULTAT.md": md(state, ctl), "MANIFEST.json": json.dumps(man, indent=1, sort_keys=True, ensure_ascii=False)}


def write() -> None:
    st = json.loads(run.ROWS.read_text())
    st.update({"code_sha": S.code_sha(), "card_sha": S.card_sha(), "inputs_sha": run.inputs_sha(), "registry": snapshot()})
    ctl = json.loads((S.REZ / "CONTROL.json").read_text())
    run.save(st)
    for n, t in outputs(st, ctl).items():
        (S.REZ / n).write_text(t)


def check() -> list:
    """Только чтение: строки dev/full из рядов = `ROWS.json`; файлы выходов = сборке из `ROWS.json`; sha кода и карточки = записанным."""
    bad, st = [], json.loads(run.ROWS.read_text())
    ctl = json.loads((S.REZ / "CONTROL.json").read_text())
    for k in ("code_sha", "card_sha"):
        if st[k] != getattr(S, k)():
            bad.append(f"{k} изменился после записи")
    ref = frames.refs("dev")
    for i, r in st["dev"].items():
        if abs(frames.dev_row(r["step"], r["variant"], ref)["m17_dev"] - r["m17_dev"]) > 1e-12:
            bad.append(f"{i}: М17 dev из ряда расходится с ROWS.json")
    fref = frames.refs("full")
    for i, r in st["full"].items():
        if abs(frames.add_full(st["dev"][i], fref)["m17_full"] - r["m17_full"]) > 1e-12:
            bad.append(f"{i}: М17 full из ряда расходится с ROWS.json")
    for n, t in outputs(st, ctl).items():
        if (S.REZ / n).read_text() != t:
            bad.append(f"{n} не равен сборке из ROWS.json")
    return bad


# ---- поправка 2026: окно full — по дате прогноза; число и тот же ряд по дате цели (04.12.2026, Ж-348 п. 1, п. 4) ----------------------------------------------------
def _shown(r: dict) -> str:
    return S.UPR8_ID[r["step"]] + "·" + r["variant"] if S.STEPS[r["step"]].existing and r["variant"] == S.K1 else r["id"]


def with_tp(fs: list, tp: pd.DataFrame | None = None) -> list:
    """Кадры ряда со столбцом tp (дата цели t⁺ из панели: date, ticker, tp5; читаются только эти столбцы); пара без t⁺ — отказ."""
    P = (kcalc._tp_table() if tp is None else tp)[["date", "ticker", f"tp{S.H}"]].rename(columns={f"tp{S.H}": "tp"})
    out = [d.merge(P, on=["date", "ticker"], how="left") for d in fs]
    if any(m["tp"].isna().any() for m in out):
        raise ValueError("t⁺ не найдено")
    return out


def by_target(fs: list, tp: pd.DataFrame | None = None) -> tuple:
    """(кадры без пар с t⁺ > 31.12.2025, {n, tp_min, tp_max} отброшенных пар одного кадра). Окно full по дате цели."""
    w = with_tp(fs, tp)
    cut = [m[m["tp"] > TP_END] for m in w]
    if len({len(c) for c in cut}) != 1:
        raise ValueError("число отброшенных пар различается по зёрнам")
    return [m[m["tp"] <= TP_END][["date", "ticker", "rv", "f"]].reset_index(drop=True) for m in w], {"n": len(cut[0]), "tp_min": cut[0]["tp"].min(), "tp_max": cut[0]["tp"].max()}


def popravka_data(st: dict, tp: pd.DataFrame | None = None) -> dict:
    """{rows: {id: {fwd, tgt, shown}}, drop}: по дате прогноза — из состояния (`STUPENI.csv`); по дате цели — пересчёт из рядов; база K2 — из рядов опоры."""
    ref = frames.refs("full")
    kt, drop = by_target(ref["K2"], tp)
    rows = {"K2": {"fwd": decide.own_m17(ref["K2"], "full"), "tgt": decide.own_m17(kt, "full"), "shown": "K2 (база)"}}
    for i, r in st["full"].items():
        t, dr = by_target(frames.final(r["step"], r["variant"], "full"), tp)
        if dr != drop:
            raise ValueError(f"{i}: отброшенные пары не те же, что у базы K2")
        rows[i] = {"fwd": r["m17_full"], "tgt": decide.own_m17(t, "full"), "shown": _shown(r)}
    return {"rows": rows, "drop": drop}


def _row(x: dict) -> str:
    shift = f"{x['tgt'] - x['fwd']:+.5f}".replace(".", ",")  # запятая — только в числах, не в id
    return f"| {x['shown']} | {_r(x['fwd'])} | {_r(x['tgt'])} | {shift} |"


def popravka_md(st: dict, d: dict) -> str:
    ft = {i: {**x, "m17_full": d["rows"][i]["tgt"]} for i, x in st["full"].items()}
    sf, stg = selection(st["dev"], st["full"])[2], selection(st["dev"], ft)[2]
    gate, dr, rows = S.gate(), d["drop"], d["rows"]
    same_gate = all((x["fwd"] <= gate) == (x["tgt"] <= gate) for x in rows.values())
    head = ["| Ряд | М17 full по дате прогноза | М17 full по дате цели | сдвиг |", "|---|---|---|---|"]
    key = ("K2", S.rid("XL6", S.K1), S.rid("I5", S.K1))
    ln = ["# Поправка 2026: окно full лестницы XG5 — по дате прогноза", "",
          "Статус: поправка 04.12.2026 к `REZULTAT.md` (разработка; full — ворота цели). Прежние выходы расчёта В2 (`STUPENI.csv`, `RESHENIE.csv`, `REZULTAT.md`, `GATES_R.md`) не переписаны; числа ниже — из рядов "
          "(`python3 -m models_v2.gl3v.lest_xg5.report --popravka`; проверка только чтением — `--popravka-check`). Код расчёта (`spec.CODE_FILES`) не менялся, sha кода и карточки прежние (`MANIFEST.json`).", "",
          "## Решение владельца (дословно)", "", f"- Ж-348 п. 1: {P1}", f"- Ж-348 п. 4: {P4} Это замечание закрыто настоящей поправкой.", "",
          "## Что было неверно", "",
          "- Карточка `LESTNICA.md` (окно full: «2017–2025 (по дате цели)») и ожидание «2026 не открывается» противоречили расчёту: окно full считается по дате прогноза (год даты ≤ 2025), как у всех рядов выпуска R14.",
          "- Фраза `REZULTAT.md`, раздел «Отступления»: «Матрица признаков общего загрузчика … содержит строки до 2026-01; в обучение и тест они не входят …» верна только для строк с датой прогноза в 2026 году. "
          f"Читать её как «данные 2026 в тест не входят» нельзя: {dr['n']} пар с датой прогноза в 2025 году имеют дату цели {dr['tp_min']:%d.%m.%Y}–{dr['tp_max']:%d.%m.%Y}, их цель — RV января 2026, и они входят в М17 full.", "",
          "## Точная формулировка", "",
          f"- Окно full — по дате прогноза: год даты прогноза ≤ 2025. {dr['n']} пар (бумага, дата прогноза) с датой цели {dr['tp_min']:%d.%m.%Y}–{dr['tp_max']:%d.%m.%Y} входят в М17 full (на ряд одного зерна; у ряда из трёх зёрен — в каждом зерне).",
          f"- Самая поздняя дата цели в full — {dr['tp_max']:%d.%m.%Y}, раньше 02.03.2026: {'да' if dr['tp_max'] < pd.Timestamp('2026-03-02') else 'НЕТ'}.",
          f"- Определение и даты по всем горизонтам: `{OKNO}`. Значения RV с датами 2026 здесь не печатаются: только итоги метрики и счётчик пар.", "",
          "## Числа обоими способами (шкала О, h = 5, М17 full)", "", *head, *[_row(rows[k]) for k in key if k in rows], "",
          "Остальные ряды full (тот же расчёт):", "", *head, *[_row(x) for k, x in rows.items() if k not in key], "",
          "## Вывод", "",
          f"- Ворота {_r(gate)}: {'ни один ряд не меняет статус при обрезке по дате цели' if same_gate else 'СТАТУС ВОРОТ МЕНЯЕТСЯ у части рядов'}.",
          f"- Выбор по В2 {'не меняется' if sf['B2'] == stg['B2'] else 'МЕНЯЕТСЯ'}: по дате прогноза {sf['B2']}, по дате цели {stg['B2']}; справочно В1 {sf['B1']} / {stg['B1']}, В3 {sf['B3']} / {stg['B3']}.",
          "- `REZULTAT.md`, `STUPENI.csv` читаются как «М17 full по дате прогноза» (окно выпуска R14); таблицы не пересчитываются (Ж-348 п. 1)."]
    return "\n".join(ln) + "\n"


def popravka_write() -> str:
    p = S.REZ / POP
    if p.exists():
        raise SystemExit(f"{POP} уже записан (не перезаписывается)")
    st = json.loads(run.ROWS.read_text())
    p.write_text(popravka_md(st, popravka_data(st)), encoding="utf-8")
    return str(p)


def popravka_check(tp: pd.DataFrame | None = None) -> list:
    """Только чтение: файл поправки = сборке из рядов; числа «по дате прогноза» совпадают с `STUPENI.csv`; обрезка по дате цели действительно отбросила пары и сдвинула М17."""
    st, bad, p = json.loads(run.ROWS.read_text()), [], S.REZ / POP
    d = popravka_data(st, tp)
    stup = {r["id"]: r for r in csv.DictReader(io.StringIO((S.REZ / "STUPENI.csv").read_text(encoding="utf-8")))}
    if d["drop"]["n"] <= 0:
        bad.append("пар с датой цели в 2026 нет: обрезка по дате цели не сработала")
    for i, x in d["rows"].items():
        if i != "K2" and _r(x["fwd"]) != stup[x["shown"]]["М17_full"]:
            bad.append(f"{i}: число «по дате прогноза» не равно STUPENI.csv")
        if x["fwd"] == x["tgt"]:
            bad.append(f"{i}: по дате цели совпало с по дате прогноза (обрезка не сработала или столбцы перепутаны)")
    if not p.exists() or p.read_text(encoding="utf-8") != popravka_md(st, d):
        bad.append(f"{POP}: нет файла или не равен сборке из рядов")
    return bad


def main(argv: list) -> int:
    if argv == ["--popravka"]:
        print(popravka_write())
        return 0
    if argv == ["--popravka-check"]:
        bad = popravka_check()
        print("\n".join(bad) if bad else "popravka-check: ok")
        return 1 if bad else 0
    print("использование: --popravka | --popravka-check (расчёт и прежняя проверка — `run`)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
