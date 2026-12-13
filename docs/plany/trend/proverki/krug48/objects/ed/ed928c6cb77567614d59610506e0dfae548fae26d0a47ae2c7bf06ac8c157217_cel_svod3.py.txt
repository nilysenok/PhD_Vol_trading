"""Т-007, Л35: основное правило планки в сводке — лучшая пара `dv` (обе точки оканчиваются на `+dv`) по `mera_pair_k` основного периода. Пары с `exd`, `dvs`, `runA`, `runB` и без дивидендов
показываются, но планки по основному правилу не дают («справочно»). Чистые функции от строк `vorota.csv` и `vorota_k.csv`; бары не читаются."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_kal as K  # noqa: E402

DIV_TAGS = ("dv", "dvs", "exd", "runA", "runB")


def tag(name):
    """Дивидендная метка точки (последний `+…` из DIV_TAGS) или «-»."""
    t = name.rsplit("+", 1)[-1]
    return t if t in DIV_TAGS else "-"


def is_dv_pair(row):
    """Основное правило Т-007: обе точки пары — `dv`."""
    return tag(row["s3"]) == "dv" and tag(row["s4"]) == "dv"


def pair_key(num, k):
    """Ключ выбора лучшей пары (общий для `--itog3` и `--svod`): мера пары `mera_pair_k`, при равенстве — меньшая сумма мер двух стратегий (`S3_mera_k` + `S4_mera_k`), затем меньший номер открытия; k — строка периода."""
    return (round(float(k["mera_pair_k"]), 9), round(float(k.get("S3_mera_k") or 0) + float(k.get("S4_mera_k") or 0), 9), int(num))


def best_dv_num(rows, kmap, period=K.MAIN):
    """Номер пары `dv` с наименьшей `mera_pair_k` периода `period` среди открытий; при равной мере — с меньшей суммой мер двух стратегий (`S3_mera_k` + `S4_mera_k`), затем раньше. Нет пар `dv` — ValueError."""
    vals = [pair_key(r["num"], kmap[r["num"]][period]) for r in rows if is_dv_pair(r)]
    if not vals:
        raise ValueError("нет открытых пар, в которых обе точки оканчиваются на +dv")
    return min(vals)[2]


def ref_lines(rows, kmap):
    """Все открытия: вид пары (метки S3/S4), мера и планка основного периода; не `dv`-пары помечены «справочно» (планки по основному правилу не дают). Строки ≤ 60 знаков."""
    out = [" №  S3/S4 метки   мера %  планка  основное правило"]
    for r in rows:
        k = kmap[r["num"]][K.MAIN]
        kind = f"{tag(r['s3'])}/{tag(r['s4'])}"
        out.append(f"{int(r['num']):>2}  {kind:<11} {100 * float(k['mera_pair_k']):>7.1f}  {int(float(k['planka_k'])):>6}  " + ("да" if is_dv_pair(r) else "справочно"))
    return out


if __name__ == "__main__":
    assert tag("S3-x+dv") == "dv" and tag("S3-x+dvs") == "dvs" and tag("S3-x") == "-"
    assert is_dv_pair({"s3": "a+dv", "s4": "b+dv"}) and not is_dv_pair({"s3": "a+dv", "s4": "b+exd"})
    print("OK")
