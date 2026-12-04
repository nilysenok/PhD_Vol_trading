"""Лист H5: командная строка пакета `docs/plany/xgb/h5/`.

`--write` — пересчитать таблицы из рядов, записать `h5_*.csv`, собрать из них `KARTOCHKA_XL6K1.md`, `ZAMOROZKA.md`, `ZAMOROZKA.json`.
`--check` — только чтение: таблицы из рядов = csv на диске; документы, собранные из csv на диске, = документам на диске (№ 123).
`--g1`, `--g4`, `--g5`, `--verify` — точечные проверки гейтов (только чтение); `--check` сообщает отдельной строкой, если изменился файл независимой проверки.
Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий.
"""
from __future__ import annotations

import csv
import json
import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_xg5 import spec as S

from . import h5_calc as C, h5_doc as D, h5_pack as P, h5_snap as SN


def read_tables() -> dict:
    return {p.name: D.parse(p.read_text(encoding="utf-8")) for p in sorted(C.OUT.glob("h5_*.csv"))}


def write() -> int:
    C.OUT.mkdir(parents=True, exist_ok=True)
    for n, (cols, rows) in C.compute(None).items():  # None: снимок живых файлов выпуска берётся сейчас и записывается в h5_snap*.csv, h5_copies.csv
        (C.OUT / n).write_text(C.to_text(cols, rows), encoding="utf-8")
    for n, t in D.render(read_tables()).items():
        (C.OUT / n).write_text(t, encoding="utf-8")
    print("записано: csv и документы пакета")
    return 0


def drift(disk: dict) -> str | None:
    """Понятная строка, если файл независимой проверки изменился после сборки пакета (sha256 в `h5_verify.csv` на диске ≠ текущему файлу); иначе None."""
    p = S.ROOT / P.VERIFY_REL
    return P.verify_drift(disk.get("h5_verify.csv", []), C.sha_file(p) if p.is_file() else "")


def check() -> int:
    bad = []
    disk = read_tables()
    d = drift(disk)
    if d:
        bad.append(d)
    lost = [n for n in SN.RAW if n not in disk]
    if lost:  # без снимка пересчёт невозможен: живые файлы выпуска `--check` не читает
        print(f"{', '.join(lost)}: нет файла снимка (пересоберите пакет `h5_main --write`)")
        return 1
    new = {n: C.to_text(*v) for n, v in C.compute(disk).items()}  # снимок — с диска: живые файлы выпуска не читаются (класс № 178)
    for n, t in new.items():
        p = C.OUT / n
        if not p.exists() or p.read_text(encoding="utf-8") != t:
            bad.append(f"{n}: нет файла или не равен пересчёту из рядов и снимка")
    if set(disk) != set(new):
        bad.append(f"набор csv на диске {sorted(set(disk) ^ set(new))} не равен расчётному")
    else:
        for n, t in D.render(disk).items():
            p = C.OUT / n
            if not p.exists() or p.read_text(encoding="utf-8") != t:
                bad.append(f"{n}: нет файла или не равен сборке из csv")
    print("\n".join(bad) if bad else "check: ok")
    return 1 if bad else 0


def g1() -> int:
    rec = next(r for r in csv.DictReader((S.REZ / "RESHENIE.csv").open(encoding="utf-8")) if r["критерий"] == "B2")
    want = {"dev": C.num(rec["М17_dev"]), "full": C.num(rec["М17_full"])}
    A = C.variants(C.get("XL6K1", "dev"), C.get("XL6K1", "full"))
    got = {w: C.own_metrics(C.pair_L(A, A, w), C.YEARS[w])["m17"] for w in want}
    ok = all(abs(got[w] - want[w]) <= 5e-5 for w in want)
    print(f"G1: {'ok' if ok else 'ОШИБКА'}: dev {got['dev']:.6f} (запись {want['dev']}), full {got['full']:.6f} (запись {want['full']})")
    return 0 if ok else 1


def g4() -> int:
    z = json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    ser = {**z["series"], **z["series_meta"]}  # parquet и служебные json — отдельные ключи пакета
    bad = [f"{p}: sha расходится" for p, s in ser.items() if C.sha_file(S.ROOT / p) != s]
    man = json.loads((S.REZ / "MANIFEST.json").read_text())["code_sha"]
    if S.code_sha() != man or z["code_sha_old"] != man:
        bad.append("прежний code_sha не равен MANIFEST.json")
    if z["code_sha_ext"] != C.ext_code_sha():
        bad.append("расширенный code_sha в пакете не равен пересчёту")
    bad += g4_closure(z)
    soft = g4_soft(z)
    if soft:
        print("\n".join(f"замечание (не ошибка): инструмент выпуска изменён после сборки: {x}" for x in soft), file=sys.stderr)
    print("G4: ok: " + (f"{len(ser)} файлов рядов XL6 совпали; code_sha прежний {z['code_sha_old'][:8]}… = MANIFEST.json; расширенный {z['code_sha_ext'][:8]}… = пересчёт; "
                        f"по замыканию {z['code_sha_closure'][:8]}… ({len(z['code_files_closure'])} файлов, в том числе t2/core.py и t2/spec.py) = пересчёт; "
                        f"порядок строк {z['x0_order']['sha256'][:8]}… и xgboost {z['xgboost_version']} = текущие") if not bad else "\n".join(bad))
    return 1 if bad else 0


def g4_closure(z: dict) -> list:
    """Замыкание кода, файл порядка строк и версия xgboost в пакете = пересчёту; прежний и расширенный списки входят в замыкание."""
    files = [r["file"] for r in z["code_files_closure"]]
    hard, soft = P.closure_drift({r["file"]: r["sha256"] for r in z["code_files_closure"]}, S.ROOT)  # правка `common/fix_h*.py` основной линией — мягкое замечание (`g4_soft`), не красное
    bad = [f"замыкание: {x}" for x in hard]
    bad += ["code_sha по замыканию в пакете не равен пересчёту"] if not hard and not soft and z["code_sha_closure"] != P.closure_sha(files, S.ROOT) else []
    bad += [f"{n}: нет в замыкании" for n in ("models_v2/gl3v/t2/core.py", "models_v2/gl3v/t2/spec.py") if n not in files]
    bad += [] if P.sha256_file(S.ROOT / z["x0_order"]["path"]) == z["x0_order"]["sha256"] else ["sha256 файла порядка строк в пакете не равен файлу"]
    return bad + ([] if z["xgboost_version"] == P.xgboost_version() else [f"версия xgboost в пакете {z['xgboost_version']} ≠ текущей {P.xgboost_version()}"])


def g4_soft(z: dict) -> list:
    """Мягкие замечания по замыканию: инструменты выпуска (`common/fix_h*.py`) изменились после сборки пакета (то же — `--gotovnost`)."""
    return P.closure_drift({r["file"]: r["sha256"] for r in z["code_files_closure"]}, S.ROOT)[1]


def gotovnost() -> int:
    """Только чтение: ТЕКУЩЕЕ состояние шагов готовности по живым файлам выпуска и расхождения с снимком пакета. Ничего не пишет, код возврата 0."""
    print("\n".join(SN.live_report(read_tables(), C.reg_before_res)))
    return 0


def g5() -> int:
    rows = reestr.read(reestr.REESTR)
    res = [C.reg_before_res(rows, f"LAD.XG5.XL6.{v}") for v in ("К0", "К1")]
    for r in res:
        print(f"{r['id']}: reg {r['reg_pos']} {r['reg_time']} < res {r['res_pos']} {r['res_time']}: {'да' if r['ok'] else 'НЕТ'}")
    ok = all(r["ok"] for r in res)
    print("G5: ok" if ok else "G5: ОШИБКА")
    return 0 if ok else 1


def verify() -> int:
    """Только чтение: файл независимой проверки H5 не менялся после сборки пакета."""
    d = drift(read_tables())
    print(d or f"verify: ok: sha256 файла {P.VERIFY_REL} равен записанному в h5_verify.csv")
    return 1 if d else 0


def main(argv: list) -> int:
    cmds = {"--write": write, "--check": check, "--g1": g1, "--g4": g4, "--g5": g5, "--verify": verify, "--gotovnost": gotovnost}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: " + " | ".join(cmds), file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
