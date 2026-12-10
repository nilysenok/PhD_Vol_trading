#!/bin/sh
# Проверка канона: размер файлов кода — до limit_strok строк (.claude/kanon.json, умолчание 500).
# Запуск из корня проекта: sh .claude/kanon/kanon-check.sh [файл …]
# Без аргументов проверяет весь проект. --izmenennye (pre-commit) — только файлы коммита, и файл, который уже
# в прошлом коммите был длиннее предела, не держит коммит: чужой большой файл (образец, наследство) не режем
# (живой случай: дословная копия инструмента на 1317 строк в примерах держала каждый коммит). Код выхода 1 — есть ошибки.
set -u
. "$(dirname "$0")/pole.sh"
predel=$(param limit_strok 500)

is_code() {
    case $1 in
        *.py|*.js|*.jsx|*.mjs|*.cjs|*.ts|*.tsx|*.vue|*.svelte|*.go|*.rs|*.java|*.kt|*.kts|\
        *.swift|*.rb|*.php|*.c|*.h|*.cc|*.cpp|*.hpp|*.cs|*.scala|*.dart|*.lua|*.sh|*.bash|\
        *.zsh|*.sql|*.ex|*.exs|*.r|*.R|*.jl|*.m|*.mm) return 0 ;;
    esac
    return 1
}

is_ignored() {
    case $1 in
        node_modules/*|*/node_modules/*|vendor/*|dist/*|build/*|.venv/*|venv/*|\
        .claude/*|*.min.js|*.generated.*|*_pb2.py) return 0 ;;
    esac
    [ -f .kanon-ignore ] || return 1
    while IFS= read -r pattern; do
        case $pattern in ''|'#'*) continue ;; esac
        # Шаблон намеренно без кавычек: это glob из .kanon-ignore.
        case $1 in $pattern) return 0 ;; esac
    done < .kanon-ignore
    return 1
}

spisok=$(mktemp)
trap 'rm -f "$spisok"' EXIT

izm=; [ "${1:-}" = --izmenennye ] && { izm=1; shift; }
if [ -n "$izm" ]; then
    git diff --cached --name-only --diff-filter=ACMR > "$spisok"
elif [ "$#" -gt 0 ]; then
    for f in "$@"; do printf '%s\n' "${f#./}"; done > "$spisok"
elif git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git ls-files --cached --others --exclude-standard > "$spisok"
else
    find . -type f ! -path './.git/*' | sed 's|^\./||' > "$spisok"
fi

oshibki=0

while IFS= read -r f; do
    is_ignored "$f" && continue
    [ -f "$f" ] && is_code "$f" || continue

    stroki=$(wc -l < "$f" | tr -d ' ')
    [ -z "$izm" ] || [ "$(git show "HEAD:$f" 2> /dev/null | wc -l | tr -d ' ')" -le "$predel" ] || continue
    if [ "$stroki" -gt "$predel" ]; then
        printf 'ОШИБКА  разрезать: %s — %s строк, предел %s\n' "$f" "$stroki" "$predel"
        oshibki=$((oshibki + 1))
    fi
done < "$spisok"

[ "$oshibki" -eq 0 ] || printf 'Итог: ошибок %s.\n' "$oshibki"
[ "$oshibki" -eq 0 ]
