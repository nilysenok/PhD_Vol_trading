"""Р5-SIMPXGB: отчёты S2_DEV.md, S2_FULL.md и S2_CAL.csv из рядов (генератор; числа — только из рядов, времени и сведений о моделях).

python3 -W ignore -m models_v2.gl3v.t2s2.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Снимок входов — sha всех файлов `data/regen/gl3v/U/T2S2/*` (кроме журналов) и рядов базы: подмена любого ряда меняет шапку.
"""
from __future__ import annotations

import hashlib
import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s2 import chain, rep_dev as D, rep_full as F, spec as S

PATH = {"dev": S.DOC / "S2_DEV.md", "full": S.DOC / "S2_FULL.md"}
CAL = S.DOC / "S2_CAL.csv"


def inputs_sha() -> str:
    h = hashlib.sha256()
    files = sorted(p for p in S.OUT.glob("*") if p.is_file()) + [p for hh in S.HS for p in S.paths("B", hh)]
    for p in files:
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def counts() -> tuple:
    rows = [r for r in reestr.read() if r["id"].startswith("T2S2.")]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def recs() -> dict:
    return {h: chain.recommended(h, F.complexities(h)) for h in S.HS}


def combo_lines(rec: dict) -> list:
    """По строке на комбинацию из данных; гипотеза причины отказа — только если у отвергнутой комбинации число деревьев зафиксировано при глубине ≤ 2."""
    out = []
    for h in S.HS:
        for r in chain.combo_rows(h):
            cfg, n = chain.cfg_by_id(r["id"], h), r["ni"]
            out.append(f"- h{h} `T2S2.{r['id']}` ({chain.desc_of(r['id'], h)}; входы {cfg.cols}, глубина {cfg.depth}, потолок {cfg.cap}, фиксировано {cfg.fixed}, переобучение {cfg.refit}): "
                       f"потеря {n['loss_pct']:+.3f} %, верхняя граница {n['upper90_pct']:+.3f} %, {D.verdict(r)}.")
            if r["state"] != "принята" and cfg.fixed is not None and cfg.depth <= 2:
                out.append(f"  Гипотеза отказа (отдельным расчётом не проверялась): число деревьев зафиксировано ({cfg.fixed}) при глубине {cfg.depth}; сравнить с числом деревьев одиночных ступеней с ES в таблице сложности `S2_FULL.md`.")
    return out + [f"- рекомендована: h5 `{S.series_id(rec[5], 5)}`, h22 `{S.series_id(rec[22], 22)}`.", ""]


def notes(rec: dict) -> list:
    return ["↺ Расширение лестниц (`S2_CARD_ADD1.md`, до счёта новых ступеней): D1 (h5), F1 и R3 (h22) — лестницы дошли до конца объявленного списка без отказа, (50) требует идти до первого не прошедшего.", "",
            "↺ База сравнения — `T2U.Kv.r2` / `T2U.Kv`: наиболее точная версия на момент карточки (59), объявлена до счёта. После счёта наименьший М17 dev у принятой версии (таблица «три версии» в `S2_FULL.md`, (92)); "
            "решения (42) против неё авторами не пересчитывались — карточка зарегистрирована с прежней базой (независимый пересчёт против `T2S2.D1` h5: ни одна ступень не проходит (б), `VERIFY_R5S.md` замечание 2, (95)). "
            "Строка «против последней принятой» дана справочно.", "",
            "Комбинации (карточка §3; рекомендуется простейшая принятая версия, при отказе всех комбинаций — одиночная вершина с наименьшим числом параметров):", ""] + combo_lines(rec) + [
            "Комбинация «входы + глубина без фиксации числа деревьев» по плану карточки не строилась (расширение — только решением, ADD2 не объявлялся).", "",
            "Сложность (43): число параметров — число листьев деревьев обученных моделей; время измерено на машине с параллельной нагрузкой других листов (медиана трёх повторов): порядок величин, не точное значение. "
            "Независимой проверки нет: статус (29) не присвоен. Порог (б) — верхняя граница бутстрепа по датам: при малой потере и нулевом эффекте она зависит от шума, а не только от точности (X1 `US.X1`: +0,10 % и +4,41 %).", "",
            "N: число зарегистрированных ступеней упрощения увеличивает число проверок (42) на dev; решение — не меньшая эффективность против одной базы, не поиск лучшей версии. "
            "Данные ≥ 2026-03-02 не читались; выбор ступеней и КЛ — только на строгом dev; годы оценки 2017–2025 (в памяти панели full есть строки до 27.02.2026, как у всех full-расчётов: "
            "в обучение они не попадают, цель с t⁺ в январе–феврале 2026 входит только в М17 full по (60)).", ""]


def build(scope: str) -> str:
    reg, res = counts()
    rec = recs()
    head = {"dev": "# S2_DEV — глубокое упрощение XGBoost h5 и простота h22, dev 2017–2021", "full": "# S2_FULL — глубокое упрощение XGBoost h5 и простота h22, full 2017–2025"}[scope]
    out = [head, "", f"Статус: исследовательский результат (потолок). Карточка `S2_CARD.md` (+ `S2_CARD_ADD1.md`), регистрация до счёта; строки реестра `T2S2.*`: reg {reg}, res {res}. "
           "Решение (42) на dev (строгое окно t⁺ ≤ 31.12.2021, `stat.boot.ni_upper`, B = 2000, seed 2811, зёрна усредняются по (61)) — против базы (59). "
           f"Ряды `data/regen/gl3v/U/T2S2/*`; калибровки по вариантам — `S2_CAL.csv`; снимок входов `{inputs_sha()}`. Цель на full проверяется отдельно, full считается принятым (70).", ""]
    if scope == "dev":
        for h in S.HS:
            out += D.dev_block(h, rec[h])
        out += notes(rec)
    else:
        for h in S.HS:
            out += F.full_block(h, rec[h])
    return "\n".join(out)


def write_all(scope: str) -> None:
    PATH[scope].write_text(build(scope))
    if scope == "dev":
        CAL.write_text(D.cal_csv())


def check(scope: str) -> int:
    ok = PATH[scope].exists() and PATH[scope].read_text() == build(scope)
    if scope == "dev":
        ok = ok and CAL.exists() and CAL.read_text() == D.cal_csv()
    print(f"{PATH[scope].name}: " + ("совпадает с пересборкой" if ok else "РАСХОДИТСЯ с пересборкой"))
    return 0 if ok else 1


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        if a[0] == "--write":
            write_all(a[1])
            print(f"записан {PATH[a[1]].name}")
            return 0
        return check(a[1])
    print("python3 -m models_v2.gl3v.t2s2.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
