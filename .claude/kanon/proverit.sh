#!/bin/sh
# Команда проверки из паспорта с кэшем: тот же код уже проверен и проверка была зелёной — вывод из кэша.
# Кэш общий у агента (через vvod.sh) и у pre-commit; ключ — содержимое кода без .claude/ и *.md и сама команда.
. "$(dirname "$0")/pole.sh"
cd "$(koren)" || exit 1
cmd=$(pasport 'Проверка (одна команда)')
[ -n "$cmd" ] || { echo 'Канон: в паспорте нет команды проверки.' >&2; exit 1; }
C="$(git rev-parse --git-dir)/kanon-proverka.kesh"; h=$(printf '%s\n%s\n' "$(kod_hash)" "$cmd" | git hash-object --stdin)
P="$(git rev-parse --git-dir)/kanon-priyomka.kesh"  # приёмка (priyomka.sh) пишет сюда тот же ключ: код и команда с переводом строки
if [ -f "$P" ] && grep -qxF "$h" "$P"; then echo '(канон: этот код уже проверен приёмкой)'; exit 0; fi
if [ -f "$C" ] && [ "$(head -n 1 "$C")" = "$h" ]; then
    echo '(канон: этот код уже проверен — вывод из кэша)'; sed '1d' "$C"; exit 0
fi
# Из pre-commit git передаёт свои GIT_INDEX_FILE, GIT_DIR: проверка, которая сама зовёт git в других папках (временный
# проект, копия), писала бы в индекс этого проекта (самопроверка канона в его же pre-commit — «File name too long»)
vyvod=$(env -u GIT_INDEX_FILE -u GIT_DIR -u GIT_WORK_TREE -u GIT_PREFIX sh -c "$cmd" 2>&1); k=$?
printf '%s\n' "$vyvod"
[ "$k" -ne 0 ] || { printf '%s\n' "$h"; printf '%s\n' "$vyvod" | tail -n 40; } > "$C"
exit "$k"
