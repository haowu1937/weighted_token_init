#!/bin/bash
set -euo pipefail
umask 077
root=/home/shared/hao/wti-beauty
export WTI_STATE="$root/state"
export USER="$(id -un)"
s="$WTI_STATE"
repo=$(dirname "$(dirname "$(readlink -f "$0")")")
cd "$repo"
[[ "$(hostname -s)" == aistar-server2 && "$(id -u)" != 0 && -s "$s/beauty-policy-v2.json" ]]
unit=wti-permanent.service
ctl="$s/runnerctl"
export GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1 PYTHONNOUSERSITE=1
export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes'
unset SSH_AUTH_SOCK GH_TOKEN GITHUB_TOKEN PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
mode=$(cat "$s/permanent-mode" 2>/dev/null || echo none)
case "${1:-}" in
  install|wait|deferred|probe)
    [[ "${CONDA_DEFAULT_ENV:-}" == frec-gpu ]] || { echo 'Activate frec-gpu'; exit 1; }
    py="$CONDA_PREFIX/bin/python"
    ;;
  *)
    py=$(cat "$s/permanent-python")
    ;;
esac
export CONDA_PREFIX="$(dirname "$(dirname "$py")")" CONDA_DEFAULT_ENV=frec-gpu
export PATH="$CONDA_PREFIX/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
admin() { "$py" ops/admin.py "$@"; }
probe() {
  usermode=no
  linger=no
  if command -v systemctl >/dev/null && timeout 12 systemctl --user show-environment >/dev/null 2>&1; then usermode=yes; fi
  if command -v loginctl >/dev/null; then linger=$(timeout 12 loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown); fi
  echo "systemd-user=$usermode lingering=$linger"
}
cron_change() {
  local list
  list=$(mktemp "$s/crontab.XXXXXX")
  if ! LC_ALL=C crontab -l >"$list" 2>"$list.err"; then
    grep -q 'no crontab for' "$list.err" || { cat "$list.err"; return 1; }
  fi
  sed -i '/# wti-permanent-v3$/d' "$list"
  if [[ "$1" == add ]]; then
    printf '\n* * * * * /bin/bash %s watchdog >/dev/null 2>&1 # wti-permanent-v3\n' "$ctl" >>"$list"
  fi
  crontab "$list" || return 1
  rm -f "$list" "$list.err"
}
start_fallback() {
  [[ ! -e "$s/permanent.disabled" ]] || return 0
  if ! admin pid; then
    nohup /bin/bash "$ctl" serve </dev/null >/dev/null 2>&1 &
  fi
}
case "${1:-}" in
  probe) probe; if admin ready; then echo 'Beauty complete and lock available'; else echo 'Migration blocked'; fi ;;
  wait)
    probe
    [[ "$mode" == none ]] || { echo 'Already installed'; exit 1; }
    nohup /bin/bash "$repo/ops/manage.sh" deferred </dev/null >>"$s/migration.log" 2>&1 &
    echo "Waiting for all Beauty deliveries and the old lock. See $s/migration.log" ;;
  deferred)
    exec 8>"$s/migration.lock"
    flock -n 8 || exit 0
    echo "$(date -u) Waiting for Beauty completion"
    until admin ready; do
      [[ ! -e "$s/cancel-migration" ]] || exit 0
      sleep 60
    done
    [[ ! -e "$s/cancel-migration" ]] || exit 0
    exec 8>&-
    exec /bin/bash "$repo/ops/manage.sh" install ;;
  install)
    exec 9>"$s/install.lock"
    flock -n 9 || exit 1
    admin ready || { echo 'No switch: Beauty incomplete or service lock busy'; exit 3; }
    git config --local user.name 'WTI runner'
    git config --local user.email 'wti-runner@users.noreply.github.com'
    admin configure "${@:2}"
    printf '%s\n' "$py" >"$s/permanent-python"
    ln -sfn "$repo/ops/manage.sh" "$ctl"
    probe
    if [[ "$usermode" == yes && "$linger" != yes ]]; then
      timeout 15 loginctl --no-ask-password enable-linger "$USER" || true
      probe
    fi
    if [[ "$usermode" == yes && "$linger" == yes && "${WTI_FALLBACK:-}" != yes ]]; then
      mode=systemd
      mkdir -p "$HOME/.config/systemd/user"
      install -m 600 ops/wti-permanent.service "$HOME/.config/systemd/user/$unit"
      systemctl --user daemon-reload
      systemctl --user enable "$unit"
    elif command -v crontab >/dev/null && cron_change add; then
      mode=cron
      echo 'Cron watchdog selected. Check that cron is enabled.'
    else
      mode=nohup
      echo 'WARNING: nohup only. No automatic reboot or crash recovery.'
    fi
    echo "$mode" >"$s/permanent-mode"
    exec 9>&-
    /bin/bash "$ctl" start
    echo "Installed $mode. Use bash $ctl status" ;;
  serve)
    [[ ! -e "$s/permanent.disabled" ]] || exit 0
    export WTI_DELIVERY=branch
    if command -v gh >/dev/null && timeout 12 gh auth status --hostname github.com >/dev/null 2>&1; then export WTI_DELIVERY=pr; fi
    exec "$py" -u permanent.py serve ;;
  watchdog) [[ "$mode" != cron ]] || start_fallback ;;
  start)
    rm -f "$s/permanent.disabled"
    if [[ "$mode" == systemd ]]; then systemctl --user start "$unit"
    elif [[ "$mode" == cron || "$mode" == nohup ]]; then start_fallback
    else echo 'Run install first'; exit 1; fi ;;
  stop)
    touch "$s/permanent.disabled"
    if [[ "$mode" == systemd ]]; then systemctl --user stop "$unit"; else admin stop; fi ;;
  restart) /bin/bash "$ctl" stop; /bin/bash "$ctl" start ;;
  status)
    echo "Mode $mode"
    probe
    if admin pid; then echo 'Scanner running'; else echo 'Scanner stopped'; fi
    if [[ "$mode" == systemd ]]; then systemctl --user status "$unit" --no-pager || true; fi
    cat "$s/permanent-status.json" 2>/dev/null || true ;;
  logs) tail -n 60 -F "$s/permanent.log" ;;
  devices) admin devices "${@:2}" ;;
  resolve) admin resolve "${@:2}" ;;
  rollback)
    /bin/bash "$ctl" stop
    if [[ "$mode" == systemd ]]; then systemctl --user disable "$unit"; fi
    if [[ "$mode" == cron ]]; then cron_change remove; fi
    echo none >"$s/permanent-mode"
    echo 'Automatic scanner disabled. Legacy checkout and state preserved.' ;;
  previous)
    /bin/bash "$ctl" stop
    prior=$(admin restore)
    ln -sfn "$root/releases/$prior/ops/manage.sh" "$ctl"
    /bin/bash "$ctl" start ;;
  *) echo 'install | probe | wait | start | stop | restart | status | logs | devices INDEX... | resolve ID --confirmed-idle | previous | rollback'; exit 2 ;;
esac
