"""HARJ-ITOG2, блок 11 владельца (06.12.2026 22:31): пакет базовой — `K14.L6250.J5-6-8-10-12.W62.U125` (K14.W62). Сборка ТОЛЬКО по готовым рядам (движок не запускается, новых клеток нет): ряды базовой —
`data/regen/gl3v/HARJ/CENTR/KANDIDAT/` (клетка круга 14), строки сравнения — K11.Jl15 (`SRAVN_K11/`: копии `POD/K11` и `GLAVA3`), вторая клетка (`CENTR/KANDIDAT2/`), формула 2.6 и точные версии (готовые ряды проекта).
`stage(dest)` собирает весь пакет в каталог (таблицы, `ITOG.md`, `KONTROL.json`, ряды, README, записка), `out()` кладёт его в `docs/plany/harj/ITOG2/`, `check()` сверяет побайтно, ничего не пишет. 24 файла K11.Jl15 в `ryady/` не меняются."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from . import i2_b11_kontrol as KT, i2_b11_ryady as BR, i2_b11_tekst as BT, i2_b11_zapiska as BZ, i2_chtenie as C, i2_period2 as P2, i2_sravn as R, i2_sravn_dann as Sd, i2_spec as S, i2_tabl as T
from . import i2_ustojch as U, i2_vers_info as VI, i2_versiya as VR

BASE, OLD, SECOND = VI.BASE, VI.OLD_BASE, VI.SECOND
HARJ = S.ROOT / "data/regen/gl3v/HARJ"
DATA = {BASE: HARJ / "CENTR/KANDIDAT", SECOND: HARJ / "CENTR/KANDIDAT2", OLD: HARJ / "SRAVN_K11"}
LABELS = {OLD: f"{OLD} (прежняя базовая до 06.12.2026; круг 11) — строка сравнения", SECOND: f"{SECOND} (вторая клетка, круг 15) — строка сравнения"}
RENAME = {"DM_S_BAZOVOJ.csv": "DM_S_K11.csv"}  # в пакете базовой тест Дибольда — Мариано идёт против K11.Jl15


def comparison() -> tuple:
    """(V, V26): строки сравнения {ключ: {'Z', 'ctl', 'meta': (id, подпись, роль)}} и ряды 2026 тех, у кого они есть. Порядок: K11.Jl15, вторая клетка, формула 2.6, точные версии."""
    V, V26 = {}, {}
    for vid in (OLD, SECOND):
        Z, Z26 = VR.load(vid, DATA[vid])
        V[vid], V26[vid] = {"Z": Z, "Z26": Z26, "ctl": {"ok": True}, "meta": (vid, LABELS[vid], "строка сравнения")}, Z26
    meta = {k: (v, lab) for k, v, lab, _, _, _ in Sd.VERSIONS}
    for key, fn in (("K3.S1", Sd.stored_k3), ("EXACT", Sd.exact_series)):
        Z, ctl = fn()
        V[key] = {"Z": Z, "ctl": ctl, "meta": (*meta[key], "строка сравнения")}
    return V, V26


def sravn_period(Z: dict, Z26: dict, V: dict, V26: dict) -> pd.DataFrame:
    """Версии рядом в двух периодах: базовая первой, затем строки сравнения (М17 full, тест 2019, D, планка)."""
    rows = [P2._vrow(BASE, "базовая", Z, Z26)] + [P2._vrow(v["meta"][0], v["meta"][2], v["Z"], V26.get(k)) for k, v in V.items()]
    return pd.DataFrame(rows)


def ustojch_sravn(Z: dict, V: dict) -> pd.DataFrame:
    """Устойчивость версий тем же методом (точка, D, без года, без бумаги, бутстрап B = 9999): базовая первой; каждая версия — на своих рядах."""
    rows = [R.version_row(BASE, f"{BASE} (базовая, решение владельца 06.12.2026)", "базовая", Z, flt) for flt in R.filters(Z)]
    for v in V.values():
        vid, label, role = v["meta"]
        rows += [R.version_row(vid, label, role, v["Z"], flt) for flt in R.filters(v["Z"])]
    return pd.DataFrame(rows)


def extra_tables(Z: dict, Z26: dict, tabs: dict, V: dict, V26: dict) -> dict:
    """Таблицы пакета базовой сверх `VR.build`: по годам, тест 2019, чтения А и Б, устойчивость (без года, без бумаги, бутстрап), сравнение версий."""
    Zf, Zt = ({h: Z[(k, h)] for h in S.HORIZONS} for k in ("full", "test"))
    u = tabs["USTOJCH_DO2025.csv"]
    return {"GODA.csv": tabs["GODA.csv"], "T2019.csv": T.t2019(Zt, Zf), "CHTENIE.csv": C.table(Z), "USTOJCH_GOD.csv": u[u["вид"] == "год"].reset_index(drop=True),
            "USTOJCH_BUMAGA.csv": u[u["вид"] == "бумага"].reset_index(drop=True), "USTOJCH_BOOT.csv": U.boot_table(Z), "USTOJCH_SRAVNENIE.csv": ustojch_sravn(Z, V), "PERIOD_SRAVNENIE.csv": sravn_period(Z, Z26, V, V26)}


def build() -> dict:
    """{'b': сборка по версии (`VR.build`), 'extra': доп. таблицы, 'V', 'V26', 'kontrol': контроль против `CENTR/K14`}; контроль не пройден — `out()` откажет."""
    b = VR.build(BASE, DATA[BASE])
    V, V26 = comparison()
    extra = extra_tables(b["Z"], b["Z26"], b["tabs"], V, V26)
    tabs = {**b["tabs"], **extra}
    return {"b": b, "extra": extra, "V": V, "V26": V26, "tabs": tabs, "kontrol": KT.kontrol(b["Z"], b["Z26"], tabs, V)}


def stage(dest: Path, built: dict = None) -> dict:
    """Собирает пакет в каталог `dest`: возвращает сборку. Все файлы — как будут лежать в `ITOG2/` (кроме 24 файлов K11.Jl15 и `OTCHET_BLOK8.md`)."""
    x = built or build()
    b, tabs = x["b"], x["tabs"]
    VR.write_all(BASE, DATA[BASE], dest, shown=S.shown(S.DOCS / "ryady"), built=b)
    (dest / "DM_S_BAZOVOJ.csv").unlink()
    for n, df in {**x["extra"], "DM_S_K11.csv": b["tabs"]["DM_S_BAZOVOJ.csv"]}.items():
        (dest / n).write_text(VR.status(BASE) + "\n" + df.to_csv(index=False), encoding="utf-8")
    (dest / "KONTROL.json").write_text(json.dumps(x["kontrol"], ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (dest / "ITOG.md").write_text(BT.itog(tabs, x["kontrol"], b["Z"], x["V"], b["Z26"]), encoding="utf-8")
    BR.write_readmes(dest, b)
    (dest / BZ.NAME).write_text(BZ.zapiska(tabs, b["Z"], dest), encoding="utf-8")
    return x


def files_of(dest: Path) -> list:
    """Файлы пакета в каталоге сборки (относительные пути): всё, что сборка пишет сама."""
    return sorted(str(f.relative_to(dest)) for f in dest.rglob("*") if f.is_file())


def out() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        x = stage(Path(tmp))
        if not x["kontrol"]["ok"]:
            print("контроль против CENTR/K14 не пройден: запись отменена")
            return 1
        for rel in files_of(Path(tmp)):
            (S.DOCS / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(tmp) / rel, S.DOCS / rel)
    print(f"пакет базовой {BASE}: записано в {S.DOCS}")
    return 0


def check() -> int:
    """Пересборка во временный каталог и побайтная сверка с `ITOG2/`; ряды базовой — ещё и с `KANDIDAT/`; контроль против `CENTR/K14`; ничего не пишет."""
    with tempfile.TemporaryDirectory() as tmp:
        x = stage(Path(tmp))
        bad = [] if x["kontrol"]["ok"] else ["контроль против CENTR/K14 не пройден"]
        bad += [f"{rel}: нет или не равен пересборке" for rel in files_of(Path(tmp)) if not (S.DOCS / rel).is_file() or (S.DOCS / rel).read_bytes() != (Path(tmp) / rel).read_bytes()]
        bad += BR.bad_copies(Path(tmp))
    print("\n".join(bad) or "check: ок")
    return 1 if bad else 0
