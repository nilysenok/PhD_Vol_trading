#!/bin/sh
# Проверка перед коммитом: секреты и тяжёлые файлы. Коммит канон делает сам (git add -A) — без этой
# проверки .env, ключ или гигабайт данных уедут в историю, откуда их трудно вычистить.
# Ложное срабатывание — путь файла в .kanon-ignore. «sk-» — только с начала слова: адрес статьи «…-ri-sk-urok-…»
# принимался за ключ, и файлы сайта не коммитились (NI, 4 раза за 5 дней). --imena — только имена файлов (для хука коммита).
set -u
. "$(dirname "$0")/pole.sh"
imena=; [ "${1:-}" = --imena ] && imena=1
najden() { if [ -n "$imena" ]; then printf '%s\n' "$1"; else printf '%s  %s — %s\n' "$2" "$1" "$3"; fi; }
propustit() {
    [ -f .kanon-ignore ] || return 1
    while IFS= read -r shablon; do
        case $shablon in (''|'#'*) continue ;; esac
        case $1 in ($shablon) return 0 ;; esac
    done < .kanon-ignore
    return 1
}
spisok=$(git diff --cached --name-only --diff-filter=ACMR)  # и переименованные: git mv с ключом внутри
[ -n "$spisok" ] || exit 0
vyvod=$(printf '%s\n' "$spisok" | while IFS= read -r f; do
    propustit "$f" && continue
    case $f in
        (*.env.example|*.env.sample|*.env.template) ;;
        (.env|*/.env|.env.*|*/.env.*|*.pem|*.key|*.p12|*.pfx|id_rsa*|*/id_rsa*|id_ed25519*|*/id_ed25519*|.netrc|*/.netrc|credentials.json|*/credentials.json)
            najden "$f" СЕКРЕТ 'файл с ключами или паролями: добавь в .gitignore' ;;
    esac
    razmer=$(git cat-file -s ":$f" 2>/dev/null || echo 0)
    if [ "$razmer" -gt 52428800 ]; then
        najden "$f" ТЯЖЁЛЫЙ "$((razmer / 1048576)) МБ, больше 50: добавь в .gitignore или храни вне git"
    elif [ "$razmer" -lt 2097152 ] && git show ":$f" 2>/dev/null | LC_ALL=C grep -Eq -- '-----BEGIN [A-Z ]*PRIVATE KEY-----|(^|[^A-Za-z0-9_-])sk-(ant-)?[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}'; then
        najden "$f" СЕКРЕТ 'похоже на ключ или токен внутри: вынеси в переменную окружения'
    fi
done)
[ -z "$vyvod" ] && exit 0
printf '%s\n' "$vyvod"
exit 1
