"""Выходы расчётчика лестницы XG5: `STUPENI.csv`, `RESHENIE.csv`, `GODA_BUMAGI.csv`, `REZULTAT.md`, `MANIFEST.json` в `docs/plany/lestnicy/XG5/rezultat/`. Все числа берутся из `ROWS.json` (кадр расчёта) и `CONTROL.json`;
текст не содержит чисел, вписанных вручную (№ 125, № 140). `check` только читает (№ 123): пересчитывает строки из рядов, сверяет с `ROWS.json` и пересобирает выходы из него (счётчики реестра — снимок при записи, № 178, № 215)."""
from __future__ import annotations

import csv
import io
import json

from models_v2.gl3v.common import reestr

from . import decide, frames, run, series as SR, spec as S

YN = {True: "да", False: "нет", None: "не считалась"}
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
