"""UPR9: отчёт `UPR9.md` — пересборка из `decisions_XG1.json`, `decisions_REF22.json` и файлов прежних решений (числа только из файлов; в генератор числа не вписываются).
`--write` пишет (отказ при расхождении с существующим), `--check` пересобирает и сверяет (только чтение), `--repro-check` проверяет команды воспроизведения."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from models_v2.gl3v.upr8 import spec as S8

from . import lad, spec as S

OUT = S.DOCS / "UPR9.md"
T2S5 = S.ROOT / "docs/otchety/gl3v/T2/S5"


def _j(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def t2s5(h: int, i: str) -> dict:
    return next(s for s in _j(T2S5 / f"decisions_h{h}.json")["decisions"] if s["id"] == i)


def u8(cell: str, i: str | None = None):
    d = _j(S8.DOCS / f"decisions_{cell}.json")
    return d if i is None else next(s for s in d["steps"] if s["id"].endswith("." + i))


def pm(x: float) -> str:
    return f"{x:+.2f}"


def cx_txt(cx: dict) -> str:
    return f"{cx['leaves']:.0f} лист., {cx['trees']:.0f} дер., {cx['features']:.0f} вх."


def tm_txt(cx: dict) -> str:
    return f"{cx['fit_sec']:.3f} / {cx['pred_sec']:.4f} с"


def u8_txt(cell: str, i: str) -> str:
    s = u8(cell, i)
    v = s["vs_base"]
    return f"UPR8.{cell}.{i}: потеря {pm(v['loss_pct'])} % / граница {pm(v['upper90_pct'])} %, бумаг {v['stab']['tickers_ok']}/17, лет {v['stab']['years_ok']}/5, кризис {pm(v['crisis'][S.GATE_WINDOW])} %, " + ("принята" if s["verdict"]["accepted"] else "отклонена")


def inventory() -> list:
    d3, d2, t150, t200 = t2s5(1, "D3"), t2s5(22, "D2"), t2s5(5, "T150"), t2s5(5, "T200")
    x22, x5 = u8("XG22"), u8("XG5")
    return [
        ("XG1", "глубина", f"`T2/S5/decisions_h1.json` D3 ({u8('XG1')['base_cx']['features']:.0f} входов, глубина {d3['cfg']['depth']}, против D4): потеря {pm(d3['ni_prev']['loss_pct'])} % / граница {pm(d3['ni_prev']['upper90_pct'])} %; не хуже базы бумаг {d3['steady']['tickers_not_worse']}/17, лет {d3['steady']['years_not_worse']}/5; D2 не считалась (стоп (50))",
         "новое основание: основа I120 (UPR8, не проверялась глубина), отбор входов делает модель той же глубины. **Считается: D3 → D2**"),
        ("XG1", "деревья", f"`UPR8/decisions_XG1.json`: {u8_txt('XG1', 'G100')}; {u8_txt('XG1', 'G90')}; {u8_txt('XG1', 'C1')} (I120 + G100)", "закрыто в UPR8: сочетание I120 + G100 отклонено; не повторяется"),
        ("XG1", "листья", f"{u8_txt('XG1', 'L8')}", "закрыто в UPR8; не повторяется"),
        ("XG1", "признаки", f"{u8_txt('XG1', 'I120')}; {u8_txt('XG1', 'I60')}", "закрыто в UPR8 (I120 — текущая простая); не повторяется"),
        ("XG22", "глубина", f"`T2/S5/decisions_h22.json` D2 (глубина 2 против D3): потеря {pm(d2['ni']['loss_pct'])} % / граница {pm(d2['ni']['upper90_pct'])} %; `UPR8`: {u8_txt('XG22', 'L5')}",
         "закрыто прежними циклами (D2, D1 и 5 листьев не прошли); новый счёт — повтор. Одна **справочная строка**: ряд T2S5.D2 против L6 (без обучения, без регистрации)"),
        ("XG22", "признаки", f"вход один (`UPR8/decisions_XG22.json`, база: {x22['base_cx']['features']:.0f} вх.; F7 → F4 → F3 → F1 приняты в T2S2)", "отбирать нечего: один вход нельзя сократить"),
        ("XG22", "деревья", f"{u8_txt('XG22', 'T45')}; {u8_txt('XG22', 'C1')} (L6 + T45)", "закрыто в UPR8; не повторяется"),
        ("XG5", "деревья", f"`T2/S5/decisions_h5.json` T200: потеря {pm(t200['ni']['loss_pct'])} %, принята; T150: потеря {pm(t150['ni']['loss_pct'])} % / граница {pm(t150['ni']['upper90_pct'])} %, не принята; `UPR8`: {u8_txt('XG5', 'G200')}", "закрыто (потолок 150 не прошёл, 200 фиксированных не прошли); не повторяется"),
        ("XG5", "глубина", f"глубина {x5['base']['depth']} (пни), {x5['base_cx']['features']:.0f} → {u8('XG5', 'I5')['cx']['features']:.0f} входов (UPR8 I5 принята)", "глубину ниже 1 снижать нельзя; признаки закрыты в UPR8"),
    ]


def spec_txt(cell: str, k: str) -> str:
    return S.CAND[cell][k][1]


def dec_txt(s: dict, win) -> str:
    if s["verdict"]["accepted"]:
        return "принята" + (" (лучшая)" if s["id"] == win else "")
    return "отклонена: " + "; ".join(s["verdict"]["why"])


def row(s: dict, d: dict, name: str, win, ref=False) -> str:
    v, x = s["vs_base"], s["vs_exact"]
    return (f"| {name} | {s.get('what', '')} | {cx_txt(d['base_cx'])} | {cx_txt(s['cx'])} | {v['m17_ref']:.4f} → {v['m17_cand']:.4f} | {pm(v['loss_pct'])} / {pm(v['upper90_pct'])} | "
            f"{pm(x['loss_pct'])} / {pm(x['upper90_pct'])}; {x['stab']['tickers_ok']}/17, {x['stab']['years_ok']}/5 | {v['dm_p1']:.3f} | {v['stab']['tickers_ok']}/17, {v['stab']['years_ok']}/5 | {pm(v['crisis'][S.GATE_WINDOW])} | "
            f"{tm_txt(d['base_cx'])} → {tm_txt(s['cx'])} | {dec_txt(s, win)} (КЛ {s['kl']}) |")


HEAD = ["| Ступень | Изменение | Исходная сложность | Новая | М17 dev до → после | Потеря % / граница 90 % (против текущей простой) | Против точной: потеря / граница; бумаг, лет | DM p (кандидат лучше), dev | Бумаг ≥ / лет ≥ (против текущей простой) | Кризис 2020-02…04, % | Время обуч./прогноз (до → после) | Решение |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]


def table_cell(cell: str, d: dict) -> list:
    L = [f"### XGBoost h{S.cell_h(cell)} (`{cell}`), основа — текущая простая `{d['base_id']}`", "",
         f"База: {cx_txt(d['base_cx'])}, КЛ {d['base_cx']['kl']}, время {tm_txt(d['base_cx'])} (пересчёт базы в этом листе). Решение клетки: **{'принята ' + d['winner'] if d['winner'] else 'текущая простая сохраняется'}**.", "", *HEAD]
    for s in d["steps"]:
        s = {**s, "what": spec_txt(cell, s["id"].split(".")[-1])}
        L.append(row(s, d, s["id"], d["winner"]))
    b = d["base_vs_exact"]
    L += ["", f"Справочно: текущая простая против точной (`T2S5.S1`): потеря {pm(b['loss_pct'])} %, граница {pm(b['upper90_pct'])} %, бумаг {b['stab']['tickers_ok']}/17, лет {b['stab']['years_ok']}/5, кризис 2020 {pm(b['crisis'][S.GATE_WINDOW])} %."]
    f = d.get("full")
    if f:
        a, fx = f["add"], f["exact"]
        L += ["", f"Просмотр (71, не для выбора): full М17 текущая простая {f['m17_ref']:.4f} → {f['m17_cand']:.4f}, потеря {pm(f['loss_pct'])} %, DM p (кандидат лучше) {f['dm_p1']:.3f}; кризис 2022-02…03 {pm(f['crisis'].get('2022-02…03'))} %.",
              f"2022–2025 отдельной строкой: М17 {a['m17_ref']:.4f} → {a['m17_cand']:.4f}, потеря {pm(a['loss_pct'])} %, DM p {a['dm_p1']:.3f}. Против точной: full {fx['m17_ref']:.4f} → {fx['m17_cand']:.4f}, потеря {pm(fx['loss_pct'])} %; 2022–2025 потеря {pm(fx['add']['loss_pct'])} %, DM p {fx['add']['dm_p1']:.3f}."]
    elif d["winner"] is None:
        L += ["", "full и 2022–2025 не считались: принятой ступени нет (70, 71)."]
    return L + [""]


def table_ref() -> list:
    r = json.loads(lad.ref_path().read_text())
    r["what"] = "глубина 2 (прежний ряд T2S5.D2, 3 зерна, dev; справочно, не кандидат UPR9, нового обучения и регистрации нет)"
    d = {"base_cx": r["base_cx"]}
    return ["### XGBoost h22 (`XG22`), справочная строка, основа — текущая простая `UPR8.XG22.L6`", "", *HEAD, row(r, d, r["id"], None), "",
            "Решение XG22 по глубине: не принимается (справочная строка не кандидат); текущая простая L6 сохраняется.", ""]


def build() -> str:
    d1 = _j(lad.dec_path("XG1"))
    w = next((s for s in d1["steps"] if s["id"] == d1["winner"]), None)
    L = ["# UPR9 — следующий цикл минимально достаточных спецификаций XGBoost (Р9-UPR9, Ж-324 п. 11)", "",
         "Статус: **разработка, выбор на dev (t⁺ ≤ 31.12.2021); full и 2022–2025 — просмотр принятой**; код: sha ниже. Выбор и счёт на одном dev: числа — потолок (честной половины нет), см. `UPR9_CARD.md` п. 4.", "",
         "## 1. Решения по клеткам", "", "| Клетка | Решение | Что изменено | М17 dev до → после | Потеря % / граница |", "|---|---|---|---|---|",
         f"| XGBoost h1 | {'принята ' + w['id'] if w else 'текущая простая I120 сохраняется'} | {spec_txt('XG1', w['id'].split('.')[-1]) if w else '—'} | "
         + (f"{w['vs_base']['m17_ref']:.4f} → {w['vs_base']['m17_cand']:.4f} | {pm(w['vs_base']['loss_pct'])} / {pm(w['vs_base']['upper90_pct'])} |" if w else "— | — |"),
         "| XGBoost h5 | текущая простая I5 сохраняется | — (новых осей нет, см. п. 2) | — | — |", "| XGBoost h22 | текущая простая L6 сохраняется | — (оси закрыты, см. п. 2) | — | — |", "",
         "## 2. Инвентарь осей (что пройдено, файл; числа читаются из файлов)", "", "| Клетка | Ось | Уже пройдено | Вывод листа |", "|---|---|---|---|"]
    L += [f"| {c} | {a} | {t} | {v} |" for c, a, t, v in inventory()]
    L += ["", "## 3. Таблицы по клеткам (п. 11 Ж-324)", ""]
    L += table_cell("XG1", d1) + table_ref()
    L += ["## 4. Реестр и воспроизведение", "", f"Посчитано ступеней: {len(d1['steps'])}; зарегистрировано: {len(lad.ids_of('XG1'))}. N по своим строкам (`{S.PFX}.*` в `REESTR.csv`). Справочная строка XG22 не регистрируется.", "",
          "Команды независимого воспроизведения (из корня копии, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`; ряды существуют — перезапись запрещена, поэтому проверяющий пересчитывает в чистом каталоге через `models_v2.gl3v.upr8.gbm.compute` и сверяет побитно):", "",
          "- `python3 -m models_v2.gl3v.upr9.run --dec-check`", "- `python3 -m models_v2.gl3v.upr9.report --check`", "- `python3 -m pytest tests/test_gl3v_upr9_*.py -q`", "",
          f"Запись расчёта: sha кода `{S.code_sha()[:16]}`, sha карточки `{S.card_sha()[:16]}`, sha решений `{sha_dec()[:16]}`."]
    return "\n".join(L) + "\n"


def sha_dec() -> str:
    return hashlib.sha256("".join(p.read_text() for p in (lad.dec_path("XG1"), lad.ref_path())).encode()).hexdigest()


def main(argv: list) -> int:
    if argv == ["--write"]:
        txt = build()
        if OUT.exists() and OUT.read_text() != txt:
            print("UPR9.md уже записан с другим содержимым — перезапись запрещена", file=sys.stderr)
            return 1
        OUT.write_text(txt)
        return 0
    if argv == ["--check"]:
        ok = OUT.exists() and OUT.read_text() == build()
        print("UPR9.md совпадает с пересборкой" if ok else "UPR9.md расходится с пересборкой")
        return 0 if ok else 1
    if argv == ["--repro-check"]:
        txt = OUT.read_text()
        ok = all(x in txt for x in ["--dec-check", "report --check", "test_gl3v_upr9_"])
        print("команды воспроизведения: ok" if ok else "команд воспроизведения нет")
        return 0 if ok else 1
    print("использование: --write | --check | --repro-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
