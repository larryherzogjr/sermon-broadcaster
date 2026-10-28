#!/usr/bin/env bash
# Install a reviewed staging directory prepared for the current VM.
set -euo pipefail

stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
app_dir=/opt/sermon-broadcaster
site=/etc/nginx/sites-available/home.grace
snippet=/etc/nginx/snippets/sermon-broadcaster.conf
files=(app.py templates/index.html templates/history.html templates/feedback.html)

if [[ $EUID != 0 ]]; then
    echo "Run this installer with sudo." >&2
    exit 1
fi

# Refuse to overwrite application or nginx changes made since staging.
cmp "$site" "$stage/original-home.grace"
[[ ! -e "$snippet" ]] || { echo "Sermon snippet already exists; review it first." >&2; exit 1; }
for file in "${files[@]}"; do
    cmp "$app_dir/$file" "$stage/original/$file"
done
"$app_dir/venv/bin/python" - "$app_dir/state/jobs.db" <<'PY'
import sqlite3
import sys
with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True) as db:
    active = db.execute(
        "SELECT id, status FROM jobs WHERE status IN ('queued','running','analyzing','rendering')"
    ).fetchall()
if active:
    raise SystemExit(f"Wait for processing jobs to finish before installing: {active}")
PY

backup="$(mktemp -d /opt/sermon-proxy-backup.XXXXXXXX)"
cp -a "$site" "$backup/home.grace"
for file in "${files[@]}"; do
    mkdir -p "$backup/$(dirname "$file")"
    cp -a "$app_dir/$file" "$backup/$file"
done

rollback() {
    result=$?
    trap - EXIT
    if (( result != 0 )); then
        echo "Installation failed; restoring backup at $backup" >&2
        cp -a "$backup/home.grace" "$site"
        rm -f "$snippet"
        for file in "${files[@]}"; do
            cp -a "$backup/$file" "$app_dir/$file"
        done
        systemctl restart sermon-broadcaster
        nginx -t && systemctl reload nginx
    fi
    exit "$result"
}
trap rollback EXIT

wait_for_http() {
    local url="$1"
    shift
    local code
    echo "Waiting for HTTP 200: $url"
    for attempt in {1..30}; do
        code="$(curl --silent --show-error --connect-timeout 2 --max-time 5 \
            "$@" -o /dev/null -w '%{http_code}' "$url")" || code=000
        if [[ "$code" == 200 ]]; then
            return 0
        fi
        sleep 1
    done
    echo "HTTP check failed: $url (last status: $code)" >&2
    return 1
}

for file in "${files[@]}"; do
    # Existing ownership/mode is retained for the service account.
    cat "$stage/updated/$file" > "$app_dir/$file"
done
install -m 644 "$stage/nginx-home.grace.conf" "$snippet"
cat "$stage/updated-home.grace" > "$site"
nginx -t
systemctl restart sermon-broadcaster
wait_for_http http://127.0.0.1:5003/sermon/
wait_for_http http://127.0.0.1:5003/
systemctl reload nginx

# Trust the VM's existing private CA explicitly when checking TLS.
tls=(--cacert /var/www/grace-free/grace-free-root-ca.crt --resolve home.grace:443:127.0.0.1)
# systemctl reload returns after signaling nginx, before new workers necessarily
# accept traffic. Allow old workers to drain instead of rolling back on a 404.
wait_for_http https://home.grace/sermon/ "${tls[@]}"
wait_for_http https://home.grace/sermon/static/ui.css "${tls[@]}"
wait_for_http https://home.grace/sermon/api/history "${tls[@]}"
redirect="$(curl --silent --show-error "${tls[@]}" -o /dev/null -w '%{http_code}' https://home.grace/sermon)"
[[ "$redirect" == 308 ]]
echo "Installed: https://home.grace/sermon/ and direct port 5003 both work."
echo "Backup: $backup"
