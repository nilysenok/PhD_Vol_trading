"""K29: ключ `sborka` — вариант как сумма стратегий (S1 или S2) других вариантов. Загрузка, проверки, хэш. Контракт — `KARTOCHKA_19.md`, «Определение нового блока».

Карточка: {"id", "opisanie", "semejstvo", "ogovorka", "sborka": {"S1": [{"variant", "strategiya", "ves"}, ...], "S2": [...]}} (+ необязательное `dividendy` —
значение не важно, как у кругов с `opredelenie`). Члены — карточки `<каталог карточки>/<variant>.json`, загружаются сразу (`variant.zagruzit`).
Ошибки загрузки (`VariantOshibka`): `sborka` вместе с `S1` / `S2`; нет списка или он пуст; член — сборка; нет файла члена; `strategiya` вне S1 / S2;
`ves` ≤ 0 (не число); один и тот же член (вариант + стратегия) дважды в одном списке; лишние ключи.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import variant
from .variant import VariantOshibka

STRATEGII = ("S1", "S2")
ISPOLNENIYA = ("zakrytie_t", "otkrytie_t1")
KLYUCHI = {"id", "opisanie", "semejstvo", "ogovorka", "sborka", "dividendy"}


@dataclass(frozen=True)
class Chlen:
    variant: variant.Variant
    strategiya: str
    ves: float
    ispolnenie: str = None      # K61b: None — исполнение сборки `e`; "zakrytie_t" | "otkrytie_t1" — исполнение члена по его карточке (в хэш входит, только если задано)

    def metka(self):
        return f"{self.variant.id}:{self.strategiya}"


@dataclass(frozen=True)
class Sborka:
    id: str
    S1: tuple
    S2: tuple
    opisanie: str = ""
    semejstvo: str = ""
    ogovorka: str = ""
    dividendy: bool = False
    den: str = "fajl"           # только для сверки отсечки ворот (`para.div_sverka`, диагностика данных): osnovnaya, если все члены такие, иначе fajl


def _v(usl, msg):
    if not usl:
        raise VariantOshibka(msg)


def _chlen(e, katalog, imya, i):
    put = f"sborka.{imya}[{i}]"
    _v(isinstance(e, dict), f"{put}: ожидался объект")
    _v({"variant", "strategiya", "ves"} <= set(e) <= {"variant", "strategiya", "ves", "ispolnenie"},
       f"{put}: нужны ровно ключи variant, strategiya, ves (и необязательный ispolnenie) (получено {sorted(e)})")
    isp = e.get("ispolnenie")
    _v(isp is None or (isinstance(isp, str) and isp in ISPOLNENIYA), f"{put}.ispolnenie: {isp!r} не из {ISPOLNENIYA} и не null")
    _v(e["strategiya"] in STRATEGII, f"{put}.strategiya: {e['strategiya']!r} не из {STRATEGII}")
    _v(isinstance(e["ves"], (int, float)) and not isinstance(e["ves"], bool) and 0 < e["ves"] < float("inf"), f"{put}.ves: {e['ves']!r} — нужно число > 0")
    _v(isinstance(e["variant"], str) and e["variant"], f"{put}.variant: ожидалась строка")
    fajl = Path(katalog) / f"{e['variant']}.json"
    _v(fajl.exists(), f"{put}: нет файла члена {fajl.name}")
    _v("sborka" not in json.loads(fajl.read_text(encoding="utf-8")), f"{put}: член {e['variant']} — сама сборка")
    v = variant.zagruzit(fajl)
    _v(v.id == e["variant"], f"{put}: id внутри {fajl.name} — {v.id!r}")
    return Chlen(v, e["strategiya"], float(e["ves"]), isp)


def iz_slovarya(d, katalog):
    """Сборка из словаря карточки; `katalog` — каталог карточек членов."""
    _v(isinstance(d, dict) and "id" in d, "карточка: ожидался объект с ключом id")
    _v("S1" not in d and "S2" not in d, "карточка: `sborka` вместе с S1 / S2")
    lishnie = sorted(set(d) - KLYUCHI)
    _v(not lishnie, f"карточка: неизвестные ключи {lishnie}")
    _v(isinstance(d["id"], str) and d["id"].replace("_", "").replace("-", "").isalnum(), "карточка: id — буквы, цифры, _ и -")
    sb = d["sborka"]
    _v(isinstance(sb, dict) and set(sb) == set(STRATEGII), "sborka: нужны ровно ключи S1 и S2")
    spiski = {}
    for imya in STRATEGII:
        _v(isinstance(sb[imya], list) and sb[imya], f"sborka.{imya}: пустой список")
        chleny = tuple(_chlen(e, katalog, imya, i) for i, e in enumerate(sb[imya]))
        metki = [c.metka() for c in chleny]
        _v(len(set(metki)) == len(metki), f"sborka.{imya}: член повторён {sorted(m for m in set(metki) if metki.count(m) > 1)}")
        _v(all(c.variant.id != d["id"] for c in chleny), f"sborka.{imya}: член совпадает с самой сборкой")
        spiski[imya] = chleny
    den = "osnovnaya" if all(c.variant.den == "osnovnaya" for s in STRATEGII for c in spiski[s]) else "fajl"
    return Sborka(d["id"], spiski["S1"], spiski["S2"], str(d.get("opisanie", "")), str(d.get("semejstvo", "")), str(d.get("ogovorka", "")),
                  d.get("dividendy", False) is True, den)


def zagruzit(path):
    """Карточка варианта или сборки (по ключу `sborka`): `variant.Variant` либо `Sborka`. Для обычного варианта — ровно `variant.zagruzit`."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    return iz_slovarya(d, path.parent) if isinstance(d, dict) and "sborka" in d else variant.iz_slovarya(d)


def _chleny_spiskom(sb):
    return {imya: [{"variant": c.variant.id, "strategiya": c.strategiya, "ves": c.ves, "hesh": variant.hesh(c.variant),
                    **({"ispolnenie": c.ispolnenie} if c.ispolnenie is not None else {})} for c in getattr(sb, imya)]
            for imya in STRATEGII}


def hesh(v):
    """sha256 описания: у обычного варианта — `variant.hesh`; у сборки — идентификатор, стратегии, веса и хэши вариантов-членов (хэш члена — по его описанию)."""
    if not isinstance(v, Sborka):
        return variant.hesh(v)
    d = {"id": v.id, "sborka": _chleny_spiskom(v)}
    if v.dividendy:
        d["dividendy"] = True
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def hesh_json(path):
    """Хэш для замка ворот (`sha_varianta_json`): у обычного варианта — хэш файла карточки; у сборки — хэш файла сборки и файлов всех её членов
    (правка JSON члена меняет хэш сборки)."""
    from . import dannye_tf
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if not (isinstance(d, dict) and "sborka" in d):
        return dannye_tf.hash_fajla(path)
    chleny = sorted({e["variant"] for imya in STRATEGII for e in d["sborka"][imya]})
    sostav = {"fajl": dannye_tf.hash_fajla(path), "chleny": {c: dannye_tf.hash_fajla(path.parent / f"{c}.json") for c in chleny}}
    return hashlib.sha256(json.dumps(sostav, sort_keys=True).encode("utf-8")).hexdigest()
