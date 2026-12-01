"""UPR10: отчёт `UPR10.md` — пересборка из `decisions_<CELL>.json` (числа только из файлов решений). `--write` пишет (отказ при расхождении с существующим), `--check` пересобирает и сверяет (только чтение),
`--repro-check` проверяет команды воспроизведения."""
from __future__ import annotations

import hashlib
import json
import sys

from . import lad, spec as S

OUT = S.DOCS / "UPR10.md"


def cname(cell: str) -> str:
    return f"{S.NAME[cell[:2]]} h{S.cell_h(cell)}"


def cx_txt(cx: dict) -> str:
    return f"{cx['leaves']:.0f} лист., {cx['trees']:.0f} дер., {cx['features']:.0f} вх."


def tm_txt(cx: dict) -> str:
    return f"{cx['fit_sec']:.3f} / {cx['pred_sec']:.4f} с"


def spec_txt(cell: str, k: str) -> str:
    return S.CAND[cell][k][1] if k in S.CAND[cell] else "сочетание принятых ступеней"


def dec_txt(s: dict, win: str | None) -> str:
    if s["verdict"]["accepted"]:
        return "принята" + (" (лучшая)" if s["id"] == win else "")
    return "отклонена: " + "; ".join(s["verdict"]["why"])


def sig_txt(s: dict) -> str:
    """Значимость отличия на dev: потеря, граница 90 % и односторонний DM p «кандидат лучше» (MDE выше потери — различить нельзя, см. карточку п. 4)."""
    v = s["vs_base"]
    return f"{v['loss_pct']:+.2f} / {v['upper90_pct']:+.2f}; DM p {v['dm_p1']:.3f}"


def table_cell(cell: str, d: dict) -> list:
    L = [f"### {cname(cell)} (`{cell}`)", "",
         f"База: {cx_txt(d['base_cx'])}, КЛ {d['base_cx']['kl']}, время {tm_txt(d['base_cx'])}. Решение клетки: **{'принята ' + d['winner'] if d['winner'] else 'база сохраняется'}**.", ""]
    L += ["| Ступень | Изменение | Исходная сложность | Новая | М17 dev до → после | Потеря % / граница 90 %; значимость | Бумаг ≥ / лет ≥ | Кризис 2020-02…04, % | Время обуч./прогноз (до → после) | Решение |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in d["steps"]:
        v, k = s["vs_base"], s["id"].split(".")[-1]
        L.append(f"| {s['id']} | {spec_txt(cell, k)} | {cx_txt(d['base_cx'])} | {cx_txt(s['cx'])} | {v['m17_ref']:.4f} → {v['m17_cand']:.4f} | {sig_txt(s)} | "
                 f"{v['stab']['tickers_ok']}/17, {v['stab']['years_ok']}/5 | {v['crisis'][S.GATE_WINDOW]:+.2f} | {tm_txt(d['base_cx'])} → {tm_txt(s['cx'])} | {dec_txt(s, d['winner'])} |")
    L.append("")
    for n, c in d.get("base_vs_other", {}).items():
        L.append(f"Справочно: база (потери трёх зёрен) против `{n}` (геометрическое среднее зёрен): потеря {c['loss_pct']:+.2f} %, граница {c['upper90_pct']:+.2f} %, бумаг {c['stab']['tickers_ok']}/17, лет {c['stab']['years_ok']}/5.")
    f = d.get("full")
    if f:
        a = f["add"]
        w = next(s for s in d["steps"] if s["id"] == d["winner"])
        L += ["", f"Просмотр (не для выбора): full М17 база {f['m17_ref']:.4f} → {f['m17_cand']:.4f}, потеря {f['loss_pct']:+.2f} %, DM p (кандидат лучше) {f['dm_p1']:.3f}; кризис 2022-02…03 {f['crisis'].get('2022-02…03'):+.2f} %."
              + (" Время обучения кандидата с отбором входов включает обучение модели важности (два обучения на якорь)." if w["cfg"].get("topk") else ""),
              f"2022–2025 отдельной строкой: М17 база {a['m17_ref']:.4f} → {a['m17_cand']:.4f}, потеря {a['loss_pct']:+.2f} %, DM p (кандидат лучше) {a['dm_p1']:.3f}."]
    return L + [""]


def sha_dec() -> str:
    return hashlib.sha256("".join(lad.dec_path(c).read_text() for c in S.CELLS).encode()).hexdigest()


def build() -> str:
    ds = {c: json.loads(lad.dec_path(c).read_text()) for c in S.CELLS}
    L = ["# UPR10 — сокращение спецификаций LightGBM h1 и h22 (Р10-UPR10, Ж-324 п. 11)", "",
         "Статус: **разработка, выбор на dev (t⁺ ≤ 31.12.2021); full и 2022–2025 — просмотр принятой ступени**; код: sha ниже. Выбор и счёт на одном dev: числа — потолок (честной половины нет), см. `UPR10_CARD.md` п. 4.", "",
         "## 1. Решения по клеткам", "", "| Клетка | Решение | Что изменено | М17 dev до → после | Потеря % / граница |", "|---|---|---|---|---|"]
    for c, d in ds.items():
        w = next((s for s in d["steps"] if s["id"] == d["winner"]), None)
        L.append(f"| {cname(c)} | {'принята ' + w['id'] if w else 'база сохраняется'} | {spec_txt(c, w['id'].split('.')[-1]) if w else '—'} | "
                 + (f"{w['vs_base']['m17_ref']:.4f} → {w['vs_base']['m17_cand']:.4f} | {sig_txt(w)} |" if w else "— | — |"))
    L += ["", "## 2. Таблицы по клеткам (п. 11 Ж-324)", ""]
    for c, d in ds.items():
        L += table_cell(c, d)
    n = sum(len(d["steps"]) for d in ds.values())
    L += ["## 3. Реестр и воспроизведение", "", f"Посчитано ступеней: {n}; зарегистрировано (с местами сочетаний): {sum(len(lad.ids_of(c)) for c in S.CELLS)}. N по своим строкам (`{S.PFX}.*` в `REESTR.csv`).", "",
          "Команды независимого воспроизведения (из корня копии, `OMP_NUM_THREADS=2`; ряды существуют — перезапись запрещена, поэтому проверяющий пересчитывает в чистом каталоге через `models_v2.gl3v.upr10.gbm.series` и сверяет побитно):", "",
          "- `python3 -m models_v2.gl3v.upr10.run --dec-check`", "- `python3 -m models_v2.gl3v.upr10.report --check`", "- `python3 -m pytest tests/test_gl3v_upr10_*.py -q`", "",
          f"Запись расчёта: sha кода `{S.code_sha()[:16]}`, sha карточки `{S.card_sha()[:16]}`, sha решений `{sha_dec()[:16]}`."]
    return "\n".join(L) + "\n"


def main(argv: list) -> int:
    if argv == ["--write"]:
        txt = build()
        if OUT.exists() and OUT.read_text() != txt:
            print("UPR10.md уже записан с другим содержимым — перезапись запрещена", file=sys.stderr)
            return 1
        OUT.write_text(txt)
        return 0
    if argv == ["--check"]:
        ok = OUT.exists() and OUT.read_text() == build()
        print("UPR10.md совпадает с пересборкой" if ok else "UPR10.md расходится с пересборкой")
        return 0 if ok else 1
    if argv == ["--repro-check"]:
        txt = OUT.read_text()
        ok = all(x in txt for x in ["--dec-check", "report --check", "test_gl3v_upr10_"])
        print("команды воспроизведения: ok" if ok else "команд воспроизведения нет")
        return 0 if ok else 1
    print("использование: --write | --check | --repro-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
