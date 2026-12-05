"""dev-оценка ступеней листа Л5 (Т20ц), одиннадцать форм, только h5 и h22 (образец `st18_ocenka`):

  python3 -m models_v2.gl3v.xgbtik.st19_ocenka [--stupen T20c_0]

Окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021 (фильтр при чтении; файлы якорей ≥ 2022 не открываются; 2019 и full не выдаются). Пишет
`docs/plany/xgb/tik/krug_7/OCENKA_dev_L5.csv` (ступень, h, форма, М17 dev); строки оценённых ступеней заменяются, остальные сохраняются. Печатаются только М17 dev.
Цель метрики — RV одного дня t+h (столбец `rv` ячейки), не среднее.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import ocenka, st14_forms, st19_stages
from .consts import CELLS, DOC

OUT = DOC / "krug_7" / "OCENKA_dev_L5.csv"
HEAD = ["stupen", "h", "forma", "M17_dev"]


def evaluate(stages: list, root=CELLS) -> list:
    """[(ступень, h, форма, М17 dev)] по h5 и h22; ступень без готовых ячеек пропускается с сообщением; формы без остатков Т2в — без T2v."""
    res = []
    for st in stages:
        for h in st19_stages.HORIZONS:
            rows = ocenka.read_stage(st, h, ocenka.DEV["years"], ocenka.DEV["tmax"], root, strict=False)
            if rows is None:
                print(f"{st} h{h}: ячейки не готовы, пропуск")
                continue
            full, forms = ocenka.FORMS, [f for f in ocenka.FORMS if f != "T2v" or "s2_v" in rows]
            ocenka.FORMS = tuple(forms)
            try:
                res += [(st, h, f, v) for f, met, v in ocenka.metrics(rows, ocenka.DEV) if met == "M17"]
            finally:
                ocenka.FORMS = full
    return res


def merge(res: list, path=OUT) -> None:
    """Заменить строки оценённых ступеней в файле, остальные сохранить."""
    old = list(csv.reader(open(path)))[1:] if path.exists() else []
    done = {r[0] for r in res}
    keep = [r for r in old if r[0] not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerows(keep)
        w.writerows((st, h, fo, f"{v:.6f}") for st, h, fo, v in res)


def main(argv=None) -> None:
    st19_stages.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    res = evaluate(a.stupen.split(",") if a.stupen else list(st19_stages.ORDER))
    merge(res)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(res)} строк в {OUT}")
    for st, h, fo, v in res:
        print(f"{st:10s} h{h:<2d} {fo:6s} M17 dev {v:.4f}")


if __name__ == "__main__":
    main()
