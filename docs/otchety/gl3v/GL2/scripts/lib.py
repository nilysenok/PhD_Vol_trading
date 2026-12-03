"""Общее для листа GL2: пути, чтение источников, реестр чисел (число -> источник -> sha)."""
import csv
import hashlib
import json
import os
import re

COPY = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v"
G = COPY + "/docs/otchety/gl3v/"
GL2 = G + "GL2/"
DOCX = "/Users/nilysenok/Downloads/Диссертация_Лысенок_правки_5.docx"

# Входы листа: путь от корня копии -> sha256[:16] на момент начала работы (снято до первой правки).
PIN = {
    "docs/otchety/gl3v/OTCHET_R13.md": "7e6453a40435e447",   # R14 (Л2а): пересборка после m = 9 «с сигналом» и правки генератора
    "docs/otchety/gl3v/UPR11/VERIFY_S1.md": "53b30b73c88033ae",
    "docs/otchety/gl3v/UPR11/VERIFY_UPR11.md": "4c50a01a61ebd186",
    "docs/otchety/gl3v/FIX/FIX_h1.json": "1a1fba6a9d2fd342",   # R14: после заморозки 9010324d
    "docs/otchety/gl3v/FIX/FIX_h5.json": "ce66ec7291b674cf",   # Л13: правка текста hp.note T3S2.R2 (числа те же)
    "docs/otchety/gl3v/FIX/FIX_h22.json": "5b94b7d04946e740",
    "docs/otchety/gl3v/T1/S4/SPEC_MIN.md": "f168cc430c4d0cad",
    "docs/otchety/gl3v/T1/S7/S7_CARD.md": "fdddea1d86a1d0fe",
    "docs/otchety/gl3v/T1/S7/decision.json": "4495f768c467cebe",
    "docs/otchety/gl3v/T1/S5/decision.json": "301e27cb7e7627ab",
    "docs/otchety/gl3v/T1/C10/C10_DEV.md": "337b622f2e62ded0",
    "docs/otchety/gl3v/UPR8/UPR8.md": "0a9b8314042faad1",
    "docs/otchety/gl3v/UPR8/decisions_HJ1.json": "1c54cb4d85a42c25",
    "docs/otchety/gl3v/UPR8/decisions_HJ5.json": "8be6c72c5141776f",
    "docs/otchety/gl3v/UPR8/decisions_HJ22.json": "61bf5f80dfedff07",
    "docs/otchety/gl3v/UPR8/decisions_XG1.json": "8ea35428acd73a58",
    "docs/otchety/gl3v/UPR8/decisions_XG5.json": "5cfe7366a526ad95",
    "docs/otchety/gl3v/UPR8/decisions_XG22.json": "57d0951474827f00",
    "docs/otchety/gl3v/UPR8/decisions_LG5.json": "31011f3851cafc18",
    "docs/otchety/gl3v/UPR10/UPR10.md": "12c298a8e945bb45",
    "docs/otchety/gl3v/UPR10/decisions_LG1.json": "ddafa405005f0432",
    "docs/otchety/gl3v/UPR10/decisions_LG22.json": "0c6a7148f034c08c",
    "docs/otchety/gl3v/T4/ABL/ABL.md": "d9d6745b61c58112",
    "docs/otchety/gl3v/T4/ABL/ABL_TABLE.csv": "67240c157780064c",
    "docs/otchety/gl3v/T4/K1/K1_CARD.md": "74d67dfd71b109b3",
    "docs/otchety/gl3v/T4/K1/K1S_CARD.md": "381c68ec47b54a99",
    "docs/otchety/gl3v/T4/K1/K1S_DEV.md": "21aabe7c192062e6",
    "docs/otchety/gl3v/T4/K1/K1_POTOLOK.md": "11a80f5c83fdcb32",   # R14 (Л2а): шапка — отпечаток точных версий, не sha манифестов
    "docs/otchety/gl3v/T4/K1/K1_ZAMENA.md": "24a80ebdb62036cd",
    "docs/otchety/gl3v/T4/K1/VERIFY_K1S.md": "9633f617325faeb0",
    "docs/otchety/gl3v/VERIFY_K1.md": "66c8e284357a2667",
    "docs/zadaniya/2026-12-01_gl3_paket18_blok.md": "fe22a8a3187047b9",
    "docs/resheniya/tolkovaniya.md": "eac0d0779dbdb6dd",   # Л19-К: журнал толкований с правками дирижёра (до того — Л15, толкование (147): c65e3fc78c90db2a)
    "docs/otchety/gl3v/VERIFY_STATUS_ITOG.csv": "99fc574a90256c5c",   # R14 (Л2а): реестр дополнен вердиктами после пина начала работы
    "docs/otchety/gl3v/DISS/ISHODNYE.csv": "234bfa91a828eae1",
    "docs/otchety/gl3v/TAB/CH2/CH2_TABLES.md": "bfc289fb6de50420",
    "docs/otchety/gl3v/TAB/CH2/2_5_modeli.csv": "b6917550f5e10c26",
    "docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv": "2f777bcefe6cbbe8",   # Л19-К2: T400 — metric='None' по параметрам пути (eng._params, spec.metric = qlike), подпись пути _train/params из fit_year; до того 1533cf48c7cabe70; Л19-К: сверка 165 ячеек — путь обучения XGBoost и GF175/T400 из кода (t_fitcfg), источник HP F2f (S4a/RG4, chain_h1), actual_source КЛ и деревьев F3, trees_scope; до того 2cebff6c86d803af; Л18-К3: подписи пути обучения F3 (без eval_set, n = n_json, metric None), esy=2 с запасным Y−1 у R2; actual_source целевой функции и метрики F2f/F3 — файлы кода; Л18-К: actual_source строк R2 h5 — все файлы частей значения (HP: + t3s2/spec.py, годы из его текста; целевая функция: + t3/core.py, eng.py, t3s2/fit.py; метрика: + eng.py); Л17-К2: actual_source «метрика отбора» R2 h5 — spec ряда Us.L4 + t3/core.py; Л17-К: actual_source строк R2 h5 — фактические файлы значений; Л16-К3: то же у T2S2.D1 и T2S4.Kc (метаданные U/T2S2/D1_h5.json, U/T2S4/Kc_h22.json); Л16-К2: пять версий UPR8/UPR10 и T2S5.S1 — «в таблицу не перенесено; см. метаданные ряда»
    "docs/tekst_chernoviki/2_2_1_popravka.md": "788dbb3b4550c69c",
    "docs/tekst_chernoviki/2_2_5_struktura_gibrida.md": "78ba2f8b4c2c2181",
    "docs/tekst_chernoviki/2_1_5_okno.md": "36a6c265ce46188f",
    "docs/dissertaciya/chernovik_wf_gl2_gl4.md": "9e80a553f6c1d7cf",
}
# Входы, на которые ссылаются числа, но которых нет в PIN (пин берётся при первом чтении и сверяется в CH2_SOURCES.csv).
ARCH_R11 = "FIX/arhiv/FIX_h{h}_93f1170d.json"
HS = (1, 5, 22)
MODELS = ("HAR-J", "XGBoost", "LightGBM")


def sha(path_from_root):
    with open(COPY + "/" + path_from_root, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rel(path_in_g):
    return "docs/otchety/gl3v/" + path_in_g


def jload(path_in_g):
    with open(G + path_in_g, encoding="utf-8") as f:
        return json.load(f)


def text(path_in_g):
    with open(G + path_in_g, encoding="utf-8") as f:
        return f.read()


def rcsv(path_in_g):
    with open(G + path_in_g, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def manifest(h, r11=False):
    return jload(ARCH_R11.format(h=h) if r11 else "FIX/FIX_h%d.json" % h)


def pick(h, model, role, r11=False):
    """Версии модели на горизонте h по роли: exact / simple / recommended."""
    out = []
    for v in manifest(h, r11)["versions"]:
        if v["model"] != model:
            continue
        if role == "recommended" and v.get("recommended"):
            out.append(v)
        elif role in ("exact", "simple") and v["role"] == role:
            out.append(v)
    return out


def m17dev(v):
    n = v.get("numbers") or {}
    return n.get("m17_dev", v.get("m17_dev"))


def ru(x, nd):
    s = ("%." + str(nd) + "f") % x
    return s.replace(".", ",")


class Reg:
    """Реестр чисел текста: каждое число — строка с источником."""

    FIELDS = ["id", "величина", "было", "источник_было", "стало", "значение_исходное",
              "источник_файл", "источник_место", "sha256_16", "вывод", "статус"]

    def __init__(self):
        self.rows = []
        self.sha_cache = {}

    def _sha16(self, f):
        if f not in self.sha_cache:
            self.sha_cache[f] = sha(f)[:16]
        return self.sha_cache[f]

    def n(self, key, raw, nd, file_g, place, was=None, was_src="", derived=False, scale=1.0):
        """raw — значение из источника (число или строка ячейки); возвращает текст для вставки."""
        x = float(str(raw).replace(",", ".")) * scale      # число из текстового источника может быть с десятичной запятой
        shown = ru(x, nd)
        was_shown = ""
        status = "нет источника «было»"
        if was is not None:
            was_shown = ru(float(str(was).replace(",", ".")) * scale, nd)
            status = "не изменилось" if was_shown == shown else "изменилось"
        self.rows.append({
            "id": "N%03d" % (len(self.rows) + 1), "величина": key, "было": was_shown,
            "источник_было": was_src, "стало": shown, "значение_исходное": str(raw),
            "источник_файл": rel(file_g), "источник_место": place,
            "sha256_16": self._sha16(rel(file_g)), "вывод": "да" if derived else "нет", "статус": status,
        })
        return shown

    def write_csv(self, path):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)


ALLOWED_PATTERNS = [
    r"h\s*=\s*(?:1|5|22)\b",          # горизонт
    r"\b20[12]\d\b",                  # годы
    r"\bG\d+\b",
]


def numbers_in(txt):
    """Числа текста вне разрешённых структурных шаблонов."""
    t = txt
    for p in ALLOWED_PATTERNS:
        t = re.sub(p, " ", t)
    t = re.sub(r"^#+\s*\d+(?:\.\d+)*\.?", " ", t, flags=re.M)      # номера разделов
    t = re.sub(r"Таблица\s+\d+(?:\.\d+)?", " ", t)
    return re.findall(r"(?<![\w.])\d+(?:,\d+)?(?![\w])", t)
