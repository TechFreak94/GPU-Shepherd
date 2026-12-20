#!/usr/bin/env bash
# GPU Shepherd updater: brings this clone up to date and rebuilds GPU Shepherd. Your settings,
# instances, model lists and passwords live in the data folder, not here, so they are kept, and
# so is your compose.yaml. Running instances keep running while GPU Shepherd restarts.
#
#   sudo ./update.sh              # shows what is new, asks, then updates and rebuilds
#   sudo ./update.sh --check      # only looks: exit 0 up to date, 10 an update is available
#   sudo ./update.sh --rollback   # goes back to the version before the last update
#   sudo ./update.sh --restore-settings   # puts back the settings backed up before it
#   sudo ./update.sh --set-token USER     # a GitHub token for a private repository (asks for it)
#   sudo ./update.sh --help       # every option
#
# Updates are fast-forward only: if you changed files in this folder it stops and tells you
# (or sets them aside and puts them back with --stash), and it never discards commits of yours.
# Before updating it keeps the running image and backs up your settings; if the new version fails
# to build or start, it goes back to the old one by itself and says so.
# With --enable-dashboard-updates, the dashboard can check for updates and run this script for
# you through a small systemd service, since GPU Shepherd can't rebuild itself from inside its
# container. Exit status: 0 done or up to date, 10 (--check) update available, 2 you declined,
# 1 an error.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=("$@")
CHECK=0
ASSUME_YES=0
STASH=0
REBUILD=0
SWITCH_TO=""            # --branch: the branch to follow from now on
ASKED=0                 # the switch to SWITCH_TO was already confirmed, so the update isn't asked again
ROLLBACK=0
RESTORE=0
RESTORE_FILE=""
QUIET=0
FROM_DASHBOARD=0
POWER=""                # from the dashboard: "reboot" or "poweroff" the server
FINISH=""               # internal: the commit we updated from, after re-running the new script
SERVICE=""              # enable / disable
GPU_LINKS=0             # --gpu-links: only set up the NVIDIA /dev/char links (install.sh uses it)
TOKEN_ACTION=""         # set / clear: the GitHub login used to download updates
TOKEN_USER=""
UNIT=gpu-shepherd-update
T=${UPDATE_TEST_ROOT:-}       # tests only: a pretend machine in this folder (the NVIDIA link helpers)
UNIT_DIR=$T/etc/systemd/system
CONTAINER=gpu-shepherd
MAX_LISTED=30           # commits shown in "what's new"

usage() {
    cat <<EOF
Usage: sudo ./update.sh [options]

Without options: fetch the latest version, show what changed, ask, then update this clone and
rebuild GPU Shepherd.

  --check                      only check for an update (exit 10 if there is one); changes nothing
  -y, --yes                    don't ask before updating
  --stash                      set your own changes to files in this folder aside during the update
                               and put them back afterwards (otherwise the update stops)
  --branch NAME                follow another branch of the repository (for trying changes before they are
                               released): switches this clone to it and rebuilds; --branch main goes back
  --rebuild                    rebuild and restart GPU Shepherd even if nothing new was downloaded
  --rollback                   go back to the version that ran before the last update (uses the
                               image kept from before it, so no rebuild or network is needed)
  --restore-settings [FILE]    put back the settings, instances and model lists backed up just
                               before the last update (or from FILE); the current ones are kept
                               as *.before-restore
  --set-token USER             save a GitHub user name and access token for downloading updates
                               from a private repository (asks for the token, or reads it from
                               standard input); it is kept in the clone's .git folder, readable
                               only by the clone's owner and root, and never printed
  --clear-token                forget that token again
  --enable-dashboard-updates   install a systemd service so the dashboard can check for updates
                               daily and update when you press its button
  --disable-dashboard-updates  remove that service again
  --driver-auto-updates hold|allow
                               Debian/Ubuntu: hold the NVIDIA driver out of unattended-upgrades (the
                               default, so an automatic update can't stop GPU apps until a restart),
                               or let it update the driver again
  --gpu-links                  only make sure NVIDIA GPUs stay in containers through a systemd reload
                               (/dev/char links, now and at every boot); every run does this too
  -q, --quiet                  print less
  -h, --help                   show this help
EOF
}

if [ -t 1 ]; then
    say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
    warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
    err()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; }
else
    say()  { printf '==> %s\n' "$*"; }
    warn() { printf 'warning: %s\n' "$*" >&2; }
    err()  { printf 'error: %s\n' "$*" >&2; }
fi
info() { [ "$QUIET" -eq 1 ] || say "$@"; }
have() { command -v "$1" >/dev/null 2>&1; }

# `systemctl daemon-reload` takes the GPUs away from every running container (nvidia-smi then fails
# with "Failed to initialize NVML: Unknown Error") unless /dev/char has links for the NVIDIA device
# files: a known NVIDIA Container Toolkit issue. Package updates reload systemd too, so the links
# must always be there: they are made at every run of this script (the daily check included), at
# boot by a small service (gpu-shepherd-nvidia-links), and by a udev rule when the driver loads.
# Unit files are also only rewritten when they change. (gpu-unlock.sh and nvdriver.sh have the same helpers.)
UDEV_RULE=$T/etc/udev/rules.d/71-nvidia-dev-char.rules
LINKS_UNIT=gpu-shepherd-nvidia-links.service
UNITS_CHANGED=0
put_unit() {   # put_unit FILE < text: write a unit file only if it is new or different
    local new; new=$(cat)
    if [ ! -f "$1" ] || [ "$(cat "$1")" != "$new" ]; then
        printf '%s\n' "$new" >"$1"
        UNITS_CHANGED=1
    fi
}
nvidia_host() {   # NVIDIA's driver and Container Toolkit are here (WSL2 has no device files to link)
    have nvidia-ctk && have nvidia-smi && ! grep -qi microsoft "$T/proc/version" 2>/dev/null
}
keep_gpus_through_reload() {
    nvidia_host || return 0
    nvidia-ctk system create-dev-char-symlinks --create-all >/dev/null 2>&1 || true
    [ -f "$UDEV_RULE" ] || [ -f "$T/lib/udev/rules.d/71-nvidia-dev-char.rules" ] || {
        mkdir -p "$(dirname "$UDEV_RULE")" &&
        printf '%s\n' "# Written by GPU Shepherd: keeps containers' GPUs through a systemd reload" \
            "ACTION==\"add\", DEVPATH==\"/bus/pci/drivers/nvidia\", RUN+=\"$(command -v nvidia-ctk) system create-dev-char-symlinks --create-all\"" \
            >"$UDEV_RULE"
    } 2>/dev/null || true
}
keep_gpus_after_boot() {   # the links now, and a boot service that makes them again (root, systemd)
    { { [ "$(id -u)" -eq 0 ] || [ -n "$T" ]; } && nvidia_host && have systemctl && [ -d "$T/run/systemd/system" ]; } || return 0
    keep_gpus_through_reload
    local ctk; ctk=$(command -v nvidia-ctk)
    # The udev rule runs when the driver loads, before the nvidia-uvm and nvidia-caps device files
    # exist; this runs later in the boot and makes them (and their links) as well.
    mkdir -p "$UNIT_DIR" 2>/dev/null || true
    put_unit "$UNIT_DIR/$LINKS_UNIT" <<EOF || return 0
# Written by GPU Shepherd ($HERE/update.sh). Without /dev/char links for the NVIDIA device files, a
# systemd reload takes the GPUs away from running containers ("NVML: Unknown Error").
[Unit]
Description=GPU Shepherd: /dev/char links for the NVIDIA GPUs, so containers keep them
After=systemd-modules-load.service systemd-udev-trigger.service nvidia-persistenced.service
Before=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
TimeoutStartSec=60
ExecStart=/bin/sh -c '"$ctk" system create-dev-char-symlinks --create-all --load-kernel-modules || "$ctk" system create-dev-char-symlinks --create-all'

[Install]
WantedBy=multi-user.target
EOF
    if [ "$UNITS_CHANGED" -eq 1 ]; then
        systemctl daemon-reload || true        # safe: the links were just made
        UNITS_CHANGED=0
    fi
    systemctl is-enabled --quiet "$LINKS_UNIT" 2>/dev/null || systemctl enable --no-reload "$LINKS_UNIT" >/dev/null 2>&1 || true
}
reload_units() {   # only after a unit file changed or went away
    keep_gpus_through_reload
    systemctl daemon-reload
    UNITS_CHANGED=0
}

json_str() {   # a JSON string literal
    local s=${1//\\/\\\\}
    s=${s//\"/\\\"}; s=${s//$'\t'/ }; s=${s//$'\r'/}; s=${s//$'\n'/\\n}
    s=${s//[[:cntrl:]]/}                 # any other control character would make the file unreadable as JSON
    printf '"%s"' "$s"
}

# Automatic NVIDIA driver updates. If unattended-upgrades replaces the driver's libraries while the
# old kernel module is still loaded, every GPU app that starts afterwards fails with "Driver/library
# version mismatch" until the machine restarts. So on Debian and Ubuntu, unattended-upgrades is told
# to leave the NVIDIA driver alone (every other update stays automatic); you install driver updates
# with `sudo apt upgrade` when a restart suits you, and the dashboard says when some are waiting.
# Where the driver comes as Ubuntu's ready-built modules (linux-modules-nvidia-*), new kernels wait
# too: a new kernel brings the newer driver's module, so after a reboot it wouldn't match the held
# libraries. The file is only written when it is missing, so --driver-auto-updates allow (which
# leaves it without rules) is kept; delete the file and the next run puts the hold back. The one
# change made to it later: the kernel rule is added once ready-built modules are installed.
DRIVER_HOLD=$T/etc/apt/apt.conf.d/51gpu-shepherd-nvidia
DRIVER_AUTO=""          # --driver-auto-updates hold|allow
NVDRIVER_HOLD=$T/etc/apt/apt.conf.d/52gpu-shepherd-nvdriver   # nvdriver.sh's: no new kernel while it is installed
NVIDIA_PKG='^(?!(lib)?nvidia-container).*(nvidia|libcuda|libnvcuvid|libnvoptix)'
nvidia_debs() {   # the installed NVIDIA driver packages (not the Container Toolkit or linux-firmware's files), one per line
    have dpkg-query || return 0
    dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 2>/dev/null |
        awk '$1 == "ii" && $2 ~ /nvidia|libcuda|libnvcuvid|libnvoptix/ && $2 !~ /^((lib)?nvidia-container|linux-firmware)/ { print $2 }'
}
driver_hold_active() { [ -f "$DRIVER_HOLD" ] && grep -q '^Unattended-Upgrade::Package-Blacklist' "$DRIVER_HOLD"; }
hold_driver_updates() {   # hold_driver_updates [hold|allow]: write the unattended-upgrades rules
    local mode=${1:-hold} debs add_kernels=0
    { [ "$(id -u)" -eq 0 ] || [ -n "$T" ]; } && [ -d "$T/etc/apt/apt.conf.d" ] || return 0
    if [ -z "${1:-}" ]; then          # the automatic run: only once, and only with an NVIDIA driver from apt
        if [ -e "$DRIVER_HOLD" ]; then   # ours, with rules, from before the ready-built modules were installed?
            driver_hold_active && grep -q '^// Written by GPU Shepherd' "$DRIVER_HOLD" &&
                ! grep -q '"\^linux-' "$DRIVER_HOLD" || return 0
            add_kernels=1
        fi
        debs=$(nvidia_debs)
        [ -n "$debs" ] || return 0
        [ "$add_kernels" -eq 0 ] || grep -q '^linux-modules-nvidia-' <<<"$debs" || return 0
    else
        debs=$(nvidia_debs)
    fi
    {
        echo "// Written by GPU Shepherd ($HERE/update.sh)."
        if [ "$mode" = allow ]; then
            echo "// You chose to let unattended-upgrades update the NVIDIA driver (--driver-auto-updates allow)."
            echo "// GPU apps then stop working after such an update until the machine restarts."
            echo "// Hold driver updates again with: sudo $HERE/update.sh --driver-auto-updates hold"
        else
            echo "// unattended-upgrades leaves the NVIDIA driver alone: replacing it while the old one is loaded"
            echo "// stops every GPU app until a restart. Install driver updates when a restart suits you:"
            echo "// sudo apt upgrade, then restart. Undo: sudo $HERE/update.sh --driver-auto-updates allow"
            echo "// (deleting this file only lasts until the next update)."
            echo "Unattended-Upgrade::Package-Blacklist {"
            echo "    \"$NVIDIA_PKG\";"
            if grep -q '^linux-modules-nvidia-' <<<"$debs"; then
                echo "    // ready-built driver modules: a new kernel brings the new driver's module, so it waits too"
                echo "    \"^linux-(image|headers|modules|objects|signatures|generic|lowlatency|virtual|oem)\";"
            fi
            echo "};"
        fi
    } >"$DRIVER_HOLD.tmp" && mv -f "$DRIVER_HOLD.tmp" "$DRIVER_HOLD" || { rm -f "$DRIVER_HOLD.tmp"; return 0; }
    if [ "$add_kernels" -eq 1 ]; then
        info "Automatic updates now leave the kernel alone too: it has to match the NVIDIA driver's ready-built modules."
        return 0
    fi
    [ -n "${1:-}" ] || info "Automatic updates now leave the NVIDIA driver alone, so they can't stop GPU apps until a
    restart. Install driver updates when a restart suits you (sudo apt upgrade, then restart); the dashboard
    says when some are waiting. To let them update it anyway: sudo $HERE/update.sh --driver-auto-updates allow"
}

# What the dashboard shows about the NVIDIA driver, in <data dir>/update/driver.json: the version
# of the loaded kernel module, the version of the installed libraries (different: restart needed),
# whether automatic driver updates are held, and the held updates waiting to be installed.
write_driver_status() {
    nvidia_host && [ -d "$DATA_DIR" ] || return 0
    local loaded="" installed="" lib waiting="" first=1 p
    loaded=$(head -n 1 "$T/proc/driver/nvidia/version" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -n 1 || true)
    lib=$(ldconfig -p 2>/dev/null | awk '/libnvidia-ml\.so\.1 / { print $NF; exit }' || true)
    [ -z "$lib" ] || lib=$(readlink -f "$lib" 2>/dev/null || echo "$lib")
    installed=$(sed -n 's/.*libnvidia-ml\.so\.\([0-9][0-9.]*[0-9]\)$/\1/p' <<<"$lib")
    if driver_hold_active && have apt; then
        while IFS= read -r p; do
            [ -n "$p" ] || continue
            [ "$first" -eq 1 ] || waiting+=","
            first=0; waiting+=$(json_str "$p")
        done < <(apt list --upgradable 2>/dev/null | sed -n 's|^\([^/ ]*\)/.*|\1|p' |
                 grep -E 'nvidia|libcuda|libnvcuvid|libnvoptix' | grep -vE '^(lib)?nvidia-container' || true)
    fi
    mkdir -p "$STATE_DIR" 2>/dev/null || return 0
    printf '{"checked_at":%s,"loaded":%s,"installed":%s,"held":%s,"waiting":[%s]}\n' \
        "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")" "$(json_str "$loaded")" "$(json_str "$installed")" \
        "$(driver_hold_active && echo true || echo false)" "$waiting" >"$STATE_DIR/driver.json.tmp" &&
        mv -f "$STATE_DIR/driver.json.tmp" "$STATE_DIR/driver.json" || true
}

# One update at a time (the daily check, the dashboard, system updates and you could overlap): false
# when another run holds the lock. Root's lock is in /run, which only root writes (in /tmp another
# user could put a link in its place).
update_lock() {
    local lock_dir=/tmp; [ "$(id -u)" -ne 0 ] || [ ! -d /run/lock ] || lock_dir=/run/lock
    if have flock && { exec 9>"$lock_dir/gpu-shepherd-update-$(id -u).lock"; } 2>/dev/null && ! flock -n 9; then
        return 1
    fi
    return 0
}

# System updates: Settings > System updates lists the operating system's waiting package updates and
# installs them, through the same request file as updates ("os" and refresh|check|install|install-all
# on line 2). gpushepherd/os_updates.py reads the answers in <data dir>/os-updates/: state.json (the
# run's state and the waiting packages) and log.txt (the last check or install). apt only for now
# (Debian, Ubuntu and their relatives); elsewhere the card names the command to use. "install"
# keeps the NVIDIA driver hold above: driver updates (and kernels, with ready-built driver modules)
# wait until "install-all", which then needs a restart. Driver, kernel and Docker packages that the
# server's own unattended-upgrades blacklist names wait in the same way. Every run of this script
# refreshes the list from apt's cache, so the daily check keeps it current; "check" asks the
# mirrors first.
OS_DIR=""               # set once DATA_DIR is known
os_manager() {
    if have apt-get && have dpkg-query; then echo apt
    elif have dnf; then echo dnf
    elif have zypper; then echo zypper
    elif have pacman; then echo pacman
    fi
}
os_kind() {   # os_kind PACKAGE: driver, kernel, docker or nothing (the card explains each)
    case "$1" in
        nvidia-container*|libnvidia-container*) echo "" ;;
        *nvidia*|*libcuda*|*libnvcuvid*|*libnvoptix*) echo driver ;;
        linux-image*|linux-headers*|linux-modules*|linux-objects*|linux-signatures*|linux-generic*|linux-lowlatency*|linux-virtual*|linux-oem*) echo kernel ;;
        docker*|containerd*|runc|moby-*) echo docker ;;
        *) echo "" ;;
    esac
}
os_upgradable() {   # "name suites new-version installed-version" per waiting update, from apt's cache
    apt list --upgradable 2>/dev/null |
        sed -n 's|^\([^/ ]*\)/\([^ ]*\) \([^ ]*\) [^ ]* \[upgradable from: \([^]]*\)\]$|\1 \2 \3 \4|p' || true
}
OS_HOLD_ON=0; OS_HOLD_KERNEL=0; OS_BLACKLIST=""
os_hold_rules() {   # which updates are kept back (sets OS_HOLD_ON, OS_HOLD_KERNEL and OS_BLACKLIST)
    OS_HOLD_ON=0; OS_HOLD_KERNEL=0
    # what unattended-upgrades never updates on this server, from all of apt's config files
    OS_BLACKLIST=$(apt-config dump 2>/dev/null |
        sed -n 's/^Unattended-Upgrade::Package-Blacklist:: "\(.*\)";$/\1/p' || true)
    if driver_hold_active; then
        OS_HOLD_ON=1
        if grep -q '"\^linux-' "$DRIVER_HOLD" 2>/dev/null; then OS_HOLD_KERNEL=1; fi
    fi
    # The community driver (nvdriver.sh) is built for the running kernel: kernels wait while it is installed.
    if grep -qs '"\^linux-' "$NVDRIVER_HOLD"; then OS_HOLD_ON=1; OS_HOLD_KERNEL=1; fi
}
os_held() {   # os_held KIND PACKAGE: true if the driver hold or the server's own blacklist keeps it back
    local pattern
    [ -n "$1" ] || return 1
    if [ "$OS_HOLD_ON" -eq 1 ]; then
        [ "$1" != driver ] || return 0
        [ "$1" != kernel ] || [ "$OS_HOLD_KERNEL" -eq 0 ] || return 0
    fi
    while IFS= read -r pattern; do       # regular expressions matched from the start of the name, as unattended-upgrades does
        [ -n "$pattern" ] || continue
        if grep -qP -- "^(?:$pattern)" <<<"$2" 2>/dev/null; then return 0; fi
    done <<<"$OS_BLACKLIST"
    return 1
}
os_pins() {   # apt preferences that keep each held package at its installed version (for "install")
    local name suite new old
    os_hold_rules
    while read -r name suite new old; do
        [ -n "$name" ] && os_held "$(os_kind "$name")" "$name" || continue
        printf 'Package: %s\nPin: version %s\nPin-Priority: 1001\n\n' "$name" "$old"
    done < <(os_upgradable)
}
write_os_status() {   # write_os_status idle|busy|done|failed|keep "message" (keep: the last state and message)
    [ -n "$OS_DIR" ] && [ -d "$DATA_DIR" ] || return 0
    mkdir -p "$OS_DIR" 2>/dev/null || return 0
    local state=$1 msg mgr pkgs="" first=1 name suite new old kind held security count=0 reboot=false rpkgs="" p
    local lists="" auto=false distro=""
    msg=$(json_str "${2:-}")
    if [ "$state" = keep ]; then
        state=$(sed -n 's/.*"state":"\([a-z]*\)".*/\1/p' "$OS_DIR/state.json" 2>/dev/null || true)
        msg="\"$(sed -n 's/.*"message":"\(\([^"\\]\|\\.\)*\)".*/\1/p' "$OS_DIR/state.json" 2>/dev/null || true)\""
        case "$state" in done|failed) ;; *) state=idle; msg='""' ;; esac
    fi
    mgr=$(os_manager)
    distro=$(. "$T/etc/os-release" 2>/dev/null && echo "${PRETTY_NAME:-}" || true)
    if [ "$mgr" = apt ]; then
        os_hold_rules
        while read -r name suite new old; do
            [ -n "$name" ] || continue
            count=$((count + 1)); [ "$count" -le 500 ] || continue
            kind=$(os_kind "$name"); held=false; security=false
            if os_held "$kind" "$name"; then held=true; fi
            case "$suite" in *-security*) security=true ;; esac
            [ "$first" -eq 1 ] || pkgs+=","
            first=0
            pkgs+="{\"name\":$(json_str "$name"),\"version\":$(json_str "$new"),\"from\":$(json_str "$old"),\"security\":$security,\"kind\":$(json_str "$kind"),\"held\":$held}"
        done < <(os_upgradable)
        p=$(stat -c %Y "$T/var/cache/apt/pkgcache.bin" 2>/dev/null || true)
        [ -z "$p" ] || lists=$(date -u -d "@$p" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || true)
        grep -qs 'Unattended-Upgrade "1"' "$T/etc/apt/apt.conf.d/20auto-upgrades" && auto=true
    fi
    if [ -f "$T/var/run/reboot-required" ]; then
        reboot=true; first=1
        while IFS= read -r p; do
            [ -n "$p" ] || continue
            [ "$first" -eq 1 ] || rpkgs+=","
            first=0; rpkgs+=$(json_str "$p")
        done < <(sort -u "$T/var/run/reboot-required.pkgs" 2>/dev/null | head -n 50 || true)
    fi
    printf '{"at":%s,"state":%s,"message":%s,"manager":%s,"distro":%s,"lists_at":%s,"auto_security":%s,"driver_hold":%s,"count":%s,"packages":[%s],"reboot_required":%s,"reboot_packages":[%s]}\n' \
        "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")" "$(json_str "$state")" "$msg" "$(json_str "$mgr")" \
        "$(json_str "$distro")" "$(json_str "$lists")" "$auto" "$([ "$OS_HOLD_ON" -eq 1 ] && echo true || echo false)" \
        "$count" "$pkgs" "$reboot" "$rpkgs" >"$OS_DIR/state.json.tmp" &&
        mv -f "$OS_DIR/state.json.tmp" "$OS_DIR/state.json" || true
}
os_status_refresh() {   # every run: the list from apt's cache, unless a check or install is running now
    [ -n "$OS_DIR" ] && [ -d "$DATA_DIR" ] || return 0
    if grep -qs '"state":"busy"' "$OS_DIR/state.json" &&
       [ $(( $(date +%s) - $(stat -c %Y "$OS_DIR/state.json" 2>/dev/null || echo 0) )) -lt 7200 ]; then
        return 0
    fi
    write_os_status keep
}
os_request() {   # os_request refresh|check|install|install-all, asked from the dashboard
    local action=${1:-refresh} prefs="" pins ok=0 before after
    [ -n "$OS_DIR" ] || return 0
    mkdir -p "$OS_DIR"
    if [ "$action" = refresh ]; then exec >/dev/null 2>&1; else exec >"$OS_DIR/log.txt" 2>&1; fi   # keep the last change's log
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) system updates, from the dashboard: $action"
    case "$action" in refresh|check|install|install-all) ;; *) write_os_status failed "unknown request"; return 0 ;; esac
    if ! update_lock; then
        write_os_status failed "Another update is running; try again when it has finished."; return 0
    fi
    if [ "$(os_manager)" != apt ] || [ "$action" = refresh ]; then write_os_status keep; return 0; fi
    { [ "$(id -u)" -eq 0 ] || [ -n "$T" ]; } || { write_os_status failed "update.sh isn't running as root."; return 0; }
    # no questions (keep changed config files, let needrestart only list what it would restart)
    export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l APT_LISTCHANGES_FRONTEND=none
    local opts=(-o DPkg::Lock::Timeout=600)        # unattended-upgrades may be running: wait for it
    write_os_status busy "Asking the package mirrors for updates"
    if ! apt-get "${opts[@]}" update; then
        write_os_status failed "Could not refresh the package lists (offline, or a mirror is down?); see the log."; return 0
    fi
    if [ "$action" = check ]; then write_os_status idle ""; return 0; fi
    if [ "$action" = install ]; then
        pins=$(os_pins)
        if [ -n "$pins" ]; then
            # Held updates stay at their installed versions for this run only (an apt
            # preferences file used by this command alone, so nothing is left behind if it stops).
            prefs=$(mktemp)
            { cat "$T/etc/apt/preferences" 2>/dev/null || true; echo; printf '%s\n' "$pins"; } >"$prefs"
            opts+=(-o "Dir::Etc::Preferences=$prefs")
            echo "Keeping at the installed version (Install everything includes them): $(sed -n 's/^Package: //p' <<<"$pins" | paste -sd ' ')"
        fi
    fi
    before=$(os_upgradable | wc -l)
    write_os_status busy "Installing updates"
    if apt-get "${opts[@]}" -y -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold \
            --with-new-pkgs upgrade; then ok=1; fi
    [ -z "$prefs" ] || rm -f "$prefs"
    after=$(os_upgradable | wc -l)
    write_driver_status
    if [ "$ok" -eq 1 ]; then
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done"
        write_os_status "done" "Installed $(( before > after ? before - after : 0 )) update(s)."
    else
        write_os_status failed "Some updates could not be installed; see the log."
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check)        CHECK=1; shift ;;
        -y|--yes)       ASSUME_YES=1; shift ;;
        --stash)        STASH=1; shift ;;
        --rebuild)      REBUILD=1; shift ;;
        --branch)       SWITCH_TO="${2:?--branch needs a branch name}"; REBUILD=1; shift 2 ;;
        --rollback)     ROLLBACK=1; shift ;;
        --restore-settings) RESTORE=1; shift
                        if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then RESTORE_FILE=$1; shift; fi ;;
        --set-token)    TOKEN_ACTION="set"; TOKEN_USER="${2:?--set-token needs your GitHub user name}"; shift 2 ;;
        --clear-token)  TOKEN_ACTION=clear; shift ;;
        --enable-dashboard-updates)  SERVICE=enable; shift ;;
        --disable-dashboard-updates) SERVICE=disable; shift ;;
        --from-dashboard) FROM_DASHBOARD=1; ASSUME_YES=1; shift ;;
        --finish)       FINISH="${2:?}"; shift 2 ;;
        --gpu-links)    GPU_LINKS=1; shift ;;
        --driver-auto-updates) DRIVER_AUTO="${2:-}"; shift $(( $# > 1 ? 2 : 1 ))
                        case "$DRIVER_AUTO" in hold|allow) ;; *) err "--driver-auto-updates needs hold or allow"; exit 1 ;; esac ;;
        -q|--quiet)     QUIET=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              usage >&2; err "unknown option: $1"; exit 1 ;;
    esac
done

# --------------------------------------------------------------------------- where things are

# compose.yaml values: the data folder (KEY: value or - KEY=value, with or without quotes or a
# trailing comment) and the host port mapped to 8090 ("9000:8090", 9000:8090, "127.0.0.1:9000:8090",
# "9000:8090/tcp"). Empty when not found.
compose_data_dir() {
    sed -n -E "s/^[[:space:]]*(-[[:space:]]*)?[\"']?SHEPHERD_DATA_DIR[[:space:]]*[:=][[:space:]]*//p" "$1" | head -n 1 |
        sed -E "s/[[:space:]]+#.*\$//; s/[[:space:]]+\$//; s/^[\"']//; s/[\"']\$//"
}
compose_port() {
    sed -n -E "s/^[[:space:]]*-[[:space:]]*[\"']?([0-9.]+:|\\[[0-9a-fA-F:]*\\]:)?([0-9]+):8090(\\/tcp)?[\"']?([[:space:]].*)?\$/\\2/p" "$1" | head -n 1
}

# The data folder and port come from compose.yaml, the same way install.sh reads them.
DATA_DIR=""; PORT=""
if [ -f "$HERE/compose.yaml" ]; then
    DATA_DIR=$(compose_data_dir "$HERE/compose.yaml")
    PORT=$(compose_port "$HERE/compose.yaml")
fi
DATA_DIR=${DATA_DIR:-/opt/gpu-shepherd}
PORT=${PORT:-8090}
STATE_DIR="$DATA_DIR/update"          # shared with the dashboard (same path inside the container)
STATUS="$STATE_DIR/status.json"
REQUEST="$STATE_DIR/request"
PREVIOUS="$STATE_DIR/previous-commit"
BACKUPS="$STATE_DIR/backups"
OS_DIR="$DATA_DIR/os-updates"         # system updates (see os_request)
SAVED_IMAGE=gpu-shepherd:previous   # the image that ran before the last update
SAVED_IMAGE_FILE="$STATE_DIR/previous-image"
PREV_BRANCH_FILE="$STATE_DIR/previous-branch"   # "branch commit" the clone was on before --branch switched it

# Docker is root-equivalent, so this needs root unless you can already use docker.
if [ -z "$T" ] && [ "$(id -u)" -ne 0 ] && { [ -n "$SERVICE" ] || [ -n "$DRIVER_AUTO" ] || ! docker info >/dev/null 2>&1; }; then
    have sudo || { err "run this as root"; exit 1; }
    exec sudo -- "$HERE/$(basename "$0")" "${ARGS[@]}"
fi

# Every run (the daily check too) keeps the NVIDIA /dev/char links in place: see keep_gpus_after_boot.
keep_gpus_after_boot
# ...and keeps automatic updates from swapping the NVIDIA driver under running apps (see hold_driver_updates).
if [ -n "$DRIVER_AUTO" ]; then
    [ -n "$(nvidia_debs)" ] || { err "no NVIDIA driver installed with apt here: nothing to hold"; exit 1; }
    hold_driver_updates "$DRIVER_AUTO"
    write_driver_status
    if [ "$DRIVER_AUTO" = hold ]; then say "unattended-upgrades now leaves the NVIDIA driver alone ($DRIVER_HOLD).
    Install driver updates when a restart suits you: sudo apt upgrade, then restart."
    else say "unattended-upgrades may update the NVIDIA driver again; GPU apps stop working after such an
    update until the machine restarts. Hold it again with: sudo $HERE/update.sh --driver-auto-updates hold"; fi
    exit 0
fi
hold_driver_updates
write_driver_status
# ...and the list of waiting system updates (not for Tailscale's or the card's own requests)
case "$(head -n 1 "$REQUEST" 2>/dev/null || true)" in tailscale|os) ;; *) os_status_refresh ;; esac
if [ "$GPU_LINKS" -eq 1 ]; then
    if nvidia_host; then say "NVIDIA GPUs stay in containers through a systemd reload (/dev/char links, $LINKS_UNIT)"
    else info "No NVIDIA driver and Container Toolkit here (or WSL2): no /dev/char links needed"; fi
    exit 0
fi

have git || { err "git is not installed (install it with your package manager: apt, dnf or pacman)"; exit 1; }
[ -e "$HERE/.git" ] || { err "$HERE is not a git clone, so it can't be updated in place. Clone the
       repository again, copy your compose.yaml into the new folder and run install.sh there."; exit 1; }

# git runs as the owner of the clone, so the files stay theirs and their saved credentials (for a
# private fork) are used. As root, git would also refuse a folder owned by someone else.
OWNER=$(stat -c %U "$HERE/.git")
GIT_AS=()
if [ "$(id -u)" -eq 0 ] && [ "$OWNER" != root ]; then
    owner_home=$(getent passwd "$OWNER" | cut -d: -f6)
    GIT_AS=(runuser -u "$OWNER" -- env HOME="$owner_home")
fi
# A GitHub token saved with --set-token (or from the dashboard) is used for downloads only, through
# git's own "store" helper reading this file; your git settings are left alone.
CREDENTIALS="$HERE/.git/gpu-shepherd-credentials"
g() {
    if [ -s "$CREDENTIALS" ]; then
        "${GIT_AS[@]}" git -c credential.helper= -c "credential.helper=store --file=$CREDENTIALS" -C "$HERE" "$@"
    else
        "${GIT_AS[@]}" git -C "$HERE" "$@"
    fi
}
if [ "$ASSUME_YES" -eq 1 ] || ! [ -t 0 ]; then export GIT_TERMINAL_PROMPT=0; fi   # never hang on a password prompt

ask_yes() {   # ask_yes "question" - returns 0 for yes; --yes answers yes
    [ "$ASSUME_YES" -eq 1 ] && return 0
    { : </dev/tty; } 2>/dev/null || return 0
    local answer
    while :; do
        read -r -p "$(printf '? %s [Y/n] ' "$1")" answer </dev/tty || answer=n
        case "${answer:-y}" in [Yy]|[Yy][Ee][Ss]) return 0 ;; [Nn]|[Nn][Oo]) return 1 ;; esac
        echo "    Please answer y or n."
    done
}

# --------------------------------------------------------------------------- status for the dashboard

service_enabled() { have systemctl && systemctl is-enabled --quiet "$UNIT.path" 2>/dev/null; }
# The dashboard's (experimental) gpu-unlock setting goes through gpu-unlock.sh's own small service;
# it comes with dashboard updates, and an update brings in its latest version.
unlock_service() {
    [ -f "$HERE/gpu-unlock.sh" ] && service_enabled || return 0
    bash "$HERE/gpu-unlock.sh" --install-service --quiet || warn "could not set up the gpu-unlock service (Settings > Experimental)"
}

# The same for the (experimental) community driver setting, nvdriver.sh.
nvdriver_service() {
    [ -f "$HERE/nvdriver.sh" ] && service_enabled || return 0
    bash "$HERE/nvdriver.sh" --install-service --quiet || warn "could not set up the nvdriver service (Settings > Experimental)"
}

version_at() {   # version_at REF: the version number in gpushepherd/__init__.py at that commit
    { g show "$1:gpushepherd/__init__.py" 2>/dev/null || true; } | sed -n 's/^__version__ = "\(.*\)"$/\1/p' | head -n 1
}
STEP=""                 # what is being done now, for the dashboard's progress view

# write_status STATE MESSAGE [STEP]: what the last check or update found, for the dashboard and
# for you. STATE is one of: idle, checking, updating, done, failed. STEP is one of: check, backup,
# download, rebuild, start, recover (the dashboard lists them in this order; see updates.py), and
# stays the same until the next one is given.
write_status() {
    [ -d "$DATA_DIR" ] || return 0
    mkdir -p "$STATE_DIR"
    [ -z "${3:-}" ] || STEP=$3
    local tmp="$STATUS.tmp" commits="" sha date subject first=1 changes="" f
    if [ -n "${UPSTREAM:-}" ] && [ "$1" = idle ]; then
        # the newest changelog, so the dashboard can show what an update brings before installing it
        g show "$UPSTREAM:CHANGELOG.md" >"$STATE_DIR/changelog.md.tmp" 2>/dev/null &&
            mv -f "$STATE_DIR/changelog.md.tmp" "$STATE_DIR/changelog.md" || rm -f "$STATE_DIR/changelog.md.tmp"
    fi
    if [ -n "${UPSTREAM:-}" ] && [ "${BEHIND:-0}" -gt 0 ]; then
        while IFS=$'\t' read -r sha date subject; do
            [ "$first" -eq 1 ] || commits+=","
            first=0
            commits+="{\"sha\":$(json_str "$sha"),\"date\":$(json_str "$date"),\"subject\":$(json_str "$subject")}"
        done < <(g log --format='%h%x09%cs%x09%s' -n "$MAX_LISTED" "HEAD..$UPSTREAM" 2>/dev/null)
    fi
    first=1
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        [ "$first" -eq 1 ] || changes+=","
        first=0; changes+=$(json_str "$f")
    done <<<"${LOCAL_CHANGES:-}"
    {
        printf '{"checked_at":%s,"state":%s,"step":%s,"message":%s,' "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")" \
            "$(json_str "$1")" "$(json_str "$STEP")" "$(json_str "$2")"
        printf '"version":%s,"latest_version":%s,' "$(json_str "$(version_at HEAD)")" \
            "$(json_str "$( [ -z "${UPSTREAM:-}" ] || version_at "$UPSTREAM")")"
        printf '"repo":%s,"branch":%s,"upstream":%s,' "$(json_str "$HERE")" "$(json_str "${BRANCH:-}")" \
            "$(json_str "${UPSTREAM:-}")"
        printf '"current":%s,"latest":%s,"previous":%s,"behind":%s,"ahead":%s,' \
            "$(json_str "$(g rev-parse HEAD 2>/dev/null || true)")" "$(json_str "${LATEST:-}")" \
            "$(json_str "$(cat "$PREVIOUS" 2>/dev/null || true)")" "${BEHIND:-0}" "${AHEAD:-0}"
        printf '"credentials":%s,' "$(json_str "$(token_user)")"
        printf '"branches":[%s],"branch_info":[%s],"github":%s,' "$(branch_list)" "$(branch_info)" "$(json_str "$(github_repo)")"
        printf '"local_changes":[%s],"commits":[%s],"dashboard_updates":%s}\n' "$changes" "$commits" \
            "$(service_enabled && echo true || echo false)"
    } >"$tmp"
    mv -f "$tmp" "$STATUS"
}

branch_list() {   # the remote's branches as a JSON list, newest first (from the last fetch)
    local remote=${UPSTREAM%%/*} out="" b first=1
    [ -n "$remote" ] || return 0
    while IFS= read -r b; do
        b=${b#"$remote"/}
        case "$b" in HEAD|"$remote"|"") continue ;; esac
        [ "$first" -eq 1 ] || out+=","
        first=0; out+=$(json_str "$b")
    done < <(g for-each-ref --sort=-committerdate --count=40 --format='%(refname:short)' "refs/remotes/$remote/" 2>/dev/null)
    printf '%s' "$out"
}

branch_info() {   # the same branches as JSON objects (name, date, subject), newest first, for the dashboard's picker
    local remote=${UPSTREAM%%/*} out="" b d s first=1
    [ -n "$remote" ] || return 0
    while IFS=$'\t' read -r b d s; do
        b=${b#"$remote"/}
        case "$b" in HEAD|"$remote"|"") continue ;; esac
        [ "$first" -eq 1 ] || out+=","
        first=0; out+="{\"name\":$(json_str "$b"),\"date\":$(json_str "$d"),\"subject\":$(json_str "$s"),\"version\":$(json_str "$(version_at "refs/remotes/$remote/$b")")}"
    done < <(g for-each-ref --sort=-committerdate --count=40 --format='%(refname:short)%09%(committerdate:iso-strict)%09%(contents:subject)' "refs/remotes/$remote/" 2>/dev/null)
    printf '%s' "$out"
}

github_repo() {   # owner/name when the remote is on github.com (for looking up pull requests), else nothing
    local url
    url=$(g config --get "remote.${UPSTREAM%%/*}.url" 2>/dev/null || true)
    case "$url" in
        https://github.com/*|https://*@github.com/*|git@github.com:*|ssh://git@github.com/*)
            url=${url#*github.com[:/]}; url=${url%.git}; url=${url%/}
            case "$url" in */*/*|*[!A-Za-z0-9._/-]*|"") ;; *) printf '%s' "$url" ;; esac ;;
    esac
}

fail() {   # fail "message": report it here and on the dashboard, then stop
    err "$1"
    write_status failed "$1" || true
    exit 1
}

# --------------------------------------------------------------------------- GitHub token

token_user() {   # the user name saved with the token, or nothing
    [ -s "$CREDENTIALS" ] && sed -n 's|^https://\([^:]*\):.*|\1|p' "$CREDENTIALS" | head -n 1 || true
}

# save_token USER TOKEN: GitHub user names are letters, digits and hyphens; tokens (ghp_..., github_pat_...)
# letters, digits and underscores. Checking that keeps the file's URL format safe without escaping.
save_token() {
    local user=$1 token=$2 url host
    [[ "$user" =~ ^[A-Za-z0-9][A-Za-z0-9-]{0,38}$ ]] || { err "that doesn't look like a GitHub user name"; return 1; }
    [[ "$token" =~ ^[A-Za-z0-9_]{20,255}$ ]] || { err "that doesn't look like a GitHub access token (ghp_... or github_pat_...)"; return 1; }
    url=$(g config --get "remote.$(g config --get "branch.$(g symbolic-ref --short -q HEAD).remote" || echo origin).url" 2>/dev/null || true)
    case "$url" in
        https://*) host=${url#https://}; host=${host%%/*}; host=${host##*@} ;;
        "")        host=github.com ;;
        *)         warn "this clone downloads from $url, which doesn't use HTTPS, so a token isn't used for it.
         Switch it with:  git -C $HERE remote set-url origin https://github.com/<owner>/<repo>.git"
                   host=github.com ;;
    esac
    ( umask 077; printf 'https://%s:%s@%s\n' "$user" "$token" "$host" >"$CREDENTIALS.tmp" )
    chown "$OWNER" "$CREDENTIALS.tmp" 2>/dev/null || true
    chmod 600 "$CREDENTIALS.tmp"
    mv -f "$CREDENTIALS.tmp" "$CREDENTIALS"
    say "Saved the GitHub token for $user (used for $host; only $OWNER and root can read it)"
}

clear_token() {
    rm -f "$CREDENTIALS" "$CREDENTIALS.tmp"
    say "Forgot the saved GitHub token"
}

if [ "$TOKEN_ACTION" = set ]; then
    if [ -t 0 ]; then
        echo "Create a token at https://github.com/settings/personal-access-tokens/new: a fine-grained token,"
        echo "only this repository, permission Contents: Read-only. (GitHub doesn't take passwords for git.)"
        read -r -s -p "GitHub token for $TOKEN_USER (not shown): " token </dev/tty; echo
    else
        read -r token || true
    fi
    save_token "$TOKEN_USER" "$token" || exit 1
    unset token
    CHECK=1                            # check right away, which shows whether the token works
elif [ "$TOKEN_ACTION" = clear ]; then
    clear_token
    CHECK=1
fi

# --------------------------------------------------------------------------- dashboard service

# The dashboard updates' units. Written by --enable-dashboard-updates, and again by every update
# while they are on (see refresh_update_units), so a fix to them reaches existing installs.
# The service exits 10 after a check that finds an update, which isn't a failure.
write_update_units() {
    put_unit "$UNIT_DIR/$UNIT.path" <<EOF
# Written by $HERE/update.sh --enable-dashboard-updates. Remove with --disable-dashboard-updates.
[Unit]
Description=GPU Shepherd: watch for update requests from the dashboard

[Path]
PathExists=$REQUEST

[Install]
WantedBy=multi-user.target
EOF
    put_unit "$UNIT_DIR/$UNIT.service" <<EOF
# Written by $HERE/update.sh --enable-dashboard-updates.
[Unit]
Description=GPU Shepherd: check for an update or update, as asked from the dashboard
After=docker.service network-online.target
Wants=network-online.target

[Service]
Type=oneshot
SuccessExitStatus=10
# Through bash, so SELinux (Fedora, RHEL) lets systemd run it from a clone in a home folder.
ExecStart=/bin/bash "$HERE/update.sh" --from-dashboard
EOF
    put_unit "$UNIT_DIR/$UNIT-check.service" <<EOF
# Written by $HERE/update.sh --enable-dashboard-updates.
[Unit]
Description=GPU Shepherd: check for an update (nothing is changed)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/bin/bash "$HERE/update.sh" --check --quiet
SuccessExitStatus=10
EOF
    put_unit "$UNIT_DIR/$UNIT-check.timer" <<EOF
# Written by $HERE/update.sh --enable-dashboard-updates.
[Unit]
Description=GPU Shepherd: check for an update once a day

[Timer]
OnBootSec=10min
OnCalendar=daily
RandomizedDelaySec=1h
Persistent=true

[Install]
WantedBy=timers.target
EOF
}
refresh_update_units() {   # rewrite them if they differ from this version's (root, dashboard updates on)
    [ "$(id -u)" -eq 0 ] && service_enabled || return 0
    write_update_units
    [ "$UNITS_CHANGED" -eq 0 ] || reload_units || warn "could not reload systemd after updating the update service's units"
}

if [ "$SERVICE" = enable ]; then
    { have systemctl && [ -d /run/systemd/system ]; } || { err "systemd is needed for dashboard updates (on WSL2:
       set [boot] systemd=true in /etc/wsl.conf, then wsl --shutdown in Windows)"; exit 1; }
    [ -d "$DATA_DIR" ] || { err "$DATA_DIR does not exist yet; run install.sh first"; exit 1; }
    mkdir -p "$STATE_DIR"
    # The service runs this script as root from this folder, so whoever can change the folder can
    # run commands as root. Fine for an account that can already use sudo or docker; worth knowing
    # for any other.
    if [ "$OWNER" != root ]; then
        warn "this folder belongs to $OWNER, and the update service runs update.sh from it as root:
         whoever can log in as $OWNER (or change files here) can run commands as root. If $OWNER is
         not an account you trust like root, make root the owner: sudo chown -R root:root $HERE"
    fi
    write_update_units
    [ "$UNITS_CHANGED" -eq 0 ] || reload_units
    systemctl enable --no-reload --now "$UNIT.path" "$UNIT-check.timer" >/dev/null
    unlock_service
    nvdriver_service
    say "Dashboard updates are on: GPU Shepherd checks for updates daily, and Settings > Updates"
    echo "    (or the notice on the dashboard) can check now or update. Turn it off with:"
    echo "      sudo $HERE/update.sh --disable-dashboard-updates"
    systemctl start --no-block "$UNIT-check.service" || true
    exit 0
elif [ "$SERVICE" = disable ]; then
    if have systemctl; then
        systemctl disable --no-reload --now "$UNIT.path" "$UNIT-check.timer" >/dev/null 2>&1 || true
        rm -f "$UNIT_DIR/$UNIT.path" "$UNIT_DIR/$UNIT.service" "$UNIT_DIR/$UNIT-check.service" \
              "$UNIT_DIR/$UNIT-check.timer"
        reload_units
    fi
    rm -f "$REQUEST"
    [ -f "$STATUS" ] && sed -i 's/"dashboard_updates":true/"dashboard_updates":false/' "$STATUS"
    say "Dashboard updates are off. Update from here with: sudo $HERE/update.sh"
    exit 0
fi

# --------------------------------------------------------------------------- Tailscale

# Settings > Remote access asks for these through the same request file (gpushepherd/tailscale.py
# reads the answers). Tailscale runs here on the host, so the dashboard and apps answer on this
# machine's Tailscale name. Everything goes to $TS_DIR/log.txt; the update log is left alone.
TS_DIR="$DATA_DIR/tailscale"
ts_backend() { tailscale status --json 2>/dev/null | tr -d ' \n' | sed -n 's/.*"BackendState":"\([A-Za-z]*\)".*/\1/p'; }
ts_write() {   # ts_write idle|busy|failed "message": state.json plus Tailscale's own status and serve config
    mkdir -p "$TS_DIR"
    local installed=false wsl=false
    grep -qi microsoft /proc/version 2>/dev/null && wsl=true
    if have tailscale; then
        installed=true
        tailscale status --json >"$TS_DIR/status.json.tmp" 2>/dev/null || true
        tailscale serve status --json >"$TS_DIR/serve.json.tmp" 2>/dev/null || true
        mv -f "$TS_DIR/status.json.tmp" "$TS_DIR/status.json"
        mv -f "$TS_DIR/serve.json.tmp" "$TS_DIR/serve.json"
    else
        rm -f "$TS_DIR/status.json" "$TS_DIR/serve.json"
    fi
    printf '{"installed":%s,"wsl":%s,"port":%s,"state":"%s","message":"%s","at":"%s"}\n' \
        "$installed" "$wsl" "${PORT//[^0-9]/}" "$1" "${2//\"/}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$TS_DIR/state.json.tmp"
    mv -f "$TS_DIR/state.json.tmp" "$TS_DIR/state.json"
}
ts_fail() { echo "$1"; ts_write failed "$1"; exit 0; }
ts_request() {   # ts_request refresh|install|up|down|https-on|https-off|logout
    mkdir -p "$TS_DIR"
    if [ "${1:-refresh}" = refresh ]; then exec >/dev/null 2>&1; else exec >"$TS_DIR/log.txt" 2>&1; fi   # keep the last change's log
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Tailscale, from the dashboard: ${1:-refresh}"
    local wsl=0; grep -qi microsoft /proc/version 2>/dev/null && wsl=1
    case "${1:-refresh}" in
        refresh) ts_write idle "" ;;
        install|up)
            [ "$wsl" -eq 0 ] || ts_fail "In WSL2, install Tailscale for Windows instead: the apps are reached on the Windows machine's Tailscale address."
            if ! have tailscale; then
                [ "$1" = install ] || ts_fail "Tailscale isn't installed."
                ts_write busy "Installing Tailscale"
                local script; script=$(mktemp)
                # Tailscale's own script adds its package repository for this distro (apt, dnf, pacman...).
                if ! curl -fsSL https://tailscale.com/install.sh -o "$script" || ! sh "$script"; then
                    rm -f "$script"; ts_fail "Tailscale could not be installed; see the log."
                fi
                rm -f "$script"
            fi
            systemctl enable --now tailscaled || true
            sleep 2
            case "$(ts_backend)" in
                Running) ts_write idle "Connected."; return 0 ;;
                Stopped) ts_write busy "Connecting"
                         tailscale up || ts_fail "tailscale up failed; see the log."
                         ts_write idle "Connected."; return 0 ;;
            esac
            # Log in: tailscale login waits until someone opens the link it makes (shown on the card
            # from status.json's AuthURL), so keep the status fresh while it waits, for up to 5 minutes.
            ts_write busy "Waiting for you to log in"
            timeout 300 tailscale login &
            local pid=$! i
            for i in $(seq 1 150); do
                sleep 2
                kill -0 "$pid" 2>/dev/null || break
                [ "$(ts_backend)" = Running ] && break
                [ $((i % 2)) -eq 0 ] && ts_write busy "Waiting for you to log in"
            done
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            [ "$(ts_backend)" = Running ] || ts_fail "Nobody logged in within 5 minutes. Try again to get a new link."
            ts_write idle "Connected." ;;
        down)   have tailscale || ts_fail "Tailscale isn't installed."
                tailscale down || ts_fail "tailscale down failed; see the log."
                ts_write idle "Disconnected: this machine is still in your tailnet but can't be reached through it." ;;
        logout) have tailscale || ts_fail "Tailscale isn't installed."
                tailscale logout || ts_fail "tailscale logout failed; see the log."
                ts_write idle "Logged out: this machine left your tailnet." ;;
        https-on)
            have tailscale || ts_fail "Tailscale isn't installed."
            local name
            name=$(tailscale status --json 2>/dev/null | tr -d ' \n' | sed -n 's/.*"CertDomains":\["\([^"]*\)".*/\1/p')
            [ -n "$name" ] || ts_fail "Turn on HTTPS certificates in Tailscale's admin console (DNS page) first."
            timeout 60 tailscale serve --bg --https=443 "http://127.0.0.1:${PORT//[^0-9]/}" </dev/null \
                || ts_fail "tailscale serve failed; see the log."
            ts_write idle "The dashboard is at https://$name" ;;
        https-off)
            have tailscale || ts_fail "Tailscale isn't installed."
            timeout 60 tailscale serve --https=443 off </dev/null || ts_fail "tailscale serve failed; see the log."
            ts_write idle "HTTPS is off." ;;
        *) ts_fail "unknown Tailscale request" ;;
    esac
}

# A request from the dashboard: check, update, branch, credentials, reboot/poweroff, tailscale or os
# (line 2: the branch, the Tailscale action or the system updates action). Taken (deleted) first, so systemd doesn't
# start us again for the same request; the output goes to a log the dashboard shows.
if [ "$FROM_DASHBOARD" -eq 1 ]; then
    action=$(head -n 1 "$REQUEST" 2>/dev/null | head -c 16 | tr -dc "[:lower:]" || true)
    request_arg=$(sed -n 2p "$REQUEST" 2>/dev/null | head -c 100 | tr -dc 'A-Za-z0-9._/-' || true)
    rm -f "$REQUEST"
    if [ "$action" = tailscale ]; then ts_request "$request_arg"; exit 0; fi
    if [ "$action" = os ]; then os_request "$request_arg"; exit 0; fi
    exec >"$STATE_DIR/log.txt" 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) requested from the dashboard: ${action:-nothing}"
    case "$action" in
        check)  CHECK=1 ;;
        update) REBUILD=1 ;;
        branch) [ -n "$request_arg" ] || fail "no branch name was given"; SWITCH_TO=$request_arg; REBUILD=1 ;;
        credentials)
            # the dashboard leaves "user" and "token" lines (or "clear") in a 0600 file; take them
            # out of the data folder at once, keep them in the clone, then check that they work
            creds="$STATE_DIR/credentials"
            if [ "$(head -n 1 "$creds" 2>/dev/null)" = clear ]; then
                clear_token
            else
                { read -r c_user; read -r c_token; } <"$creds" 2>/dev/null || true
                rm -f "$creds"
                save_token "${c_user:-}" "${c_token:-}" || { unset c_token; fail "The GitHub token was not saved: it doesn't look like a user name and token."; }
                unset c_token
            fi
            rm -f "$creds"
            CHECK=1 ;;
        reboot|poweroff) POWER=$action ;;     # the dashboard's top menu: restart or shut down the server
        *)      echo "unknown request; nothing done"; exit 0 ;;
    esac
fi

# One update at a time (the daily check, the dashboard and you could overlap).
if [ -z "$FINISH" ]; then
    update_lock || { err "another update is already running"; exit 1; }
fi

# Restart or shut down the server, as asked from the dashboard (never in the middle of an update,
# which the lock above refuses). Docker stops the containers; they come back with the machine.
if [ -n "${POWER:-}" ]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $([ "$POWER" = reboot ] && echo restarting || echo shutting down) the server"
    systemctl --no-block "$POWER" || { err "systemctl $POWER failed"; exit 1; }
    exit 0
fi

# --------------------------------------------------------------------------- rebuild

answers() {   # the web UI is up and its dashboard draws (older versions ignore ?full=1)
    # the dashboard is only drawn for a caller with the API token; without one this still says it answers
    local token=""
    token=$(head -n 1 "$DATA_DIR/api-token" 2>/dev/null | tr -dc 'A-Za-z0-9_-' || true)
    curl -fsS ${token:+-H "Authorization: Bearer $token"} "http://127.0.0.1:$PORT/healthz?full=1" >/dev/null 2>&1
}

restarts() { docker inspect -f '{{.RestartCount}}' "$CONTAINER" 2>/dev/null || echo 0; }

healthy() {   # wait up to 90 s for the web UI, then make sure it stays up; true if so (or curl is missing)
    local up=0 before
    have curl || return 0
    info "Waiting for the web UI"
    for _ in $(seq 1 90); do
        answers && { up=1; break; }
        sleep 1
    done
    [ "$up" -eq 1 ] || return 1
    # a version that answers once and then crashes would otherwise count as working
    before=$(restarts)
    sleep 15
    [ "$(restarts)" = "$before" ] && answers
}

# Before anything changes, keep what is needed to get back: the image GPU Shepherd is running now
# (tagged gpu-shepherd:previous, so going back needs no rebuild and no network) and a copy of the
# settings, instances and model lists (small YAML files; model files and app data are not copied).
save_recovery() {
    [ "${RECOVERY_SAVED:-0}" -eq 0 ] || return 0
    RECOVERY_SAVED=1
    local img name stamp
    write_status updating "Keeping the running version and backing up the settings" backup
    mkdir -p "$BACKUPS"
    img=$(docker inspect -f '{{.Image}}' "$CONTAINER" 2>/dev/null || true)
    name=$(docker inspect -f '{{.Config.Image}}' "$CONTAINER" 2>/dev/null || true)
    if [ -n "$img" ] && [ -n "$name" ] && docker tag "$img" "$SAVED_IMAGE" 2>/dev/null; then
        echo "$name $(g rev-parse HEAD)" >"$SAVED_IMAGE_FILE"
        info "Kept the running version as $SAVED_IMAGE, to go back to if needed"
    else
        rm -f "$SAVED_IMAGE_FILE"
    fi
    stamp="$(date -u +%Y%m%d-%H%M%S)-$(g rev-parse --short HEAD)"
    # umask: the backup holds app passwords and keys, so it is never readable by others, even briefly
    if (umask 077; cd "$DATA_DIR" && tar -czf "$BACKUPS/settings-$stamp.tar.gz" --ignore-failed-read \
            settings.yaml instances catalogs 2>/dev/null); then
        chmod 600 "$BACKUPS/settings-$stamp.tar.gz"
        echo "$BACKUPS/settings-$stamp.tar.gz" >"$STATE_DIR/last-backup"
        info "Backed up your settings to $BACKUPS/settings-$stamp.tar.gz"
        # keep the newest 10
        find "$BACKUPS" -name 'settings-*.tar.gz' -printf '%T@ %p\n' | sort -rn | tail -n +11 | cut -d' ' -f2- \
            | xargs -r rm -f
    else
        warn "could not back up the settings in $DATA_DIR (continuing)"
    fi
}

# Every rebuild leaves the image it replaces behind, untagged. Only the running image and
# gpu-shepherd:previous (for --rollback) are worth keeping, so the older builds are removed.
tidy_images() {
    local freed
    freed=$(docker image prune -f --filter "label=org.opencontainers.image.title=GPU Shepherd" 2>/dev/null \
        | sed -n 's/^Total reclaimed space: *//p')
    if [ -n "$freed" ] && [ "$freed" != "0B" ]; then info "Removed older GPU Shepherd builds ($freed)"; fi
    return 0
}

restore_settings() {   # restore_settings FILE: put the backed-up YAML files back (current ones -> .before-restore)
    local f
    while IFS= read -r f; do              # line by line: a name may have a space in it
        case "$f" in */|"") continue ;; esac
        [ ! -e "$DATA_DIR/$f" ] || cp -p "$DATA_DIR/$f" "$DATA_DIR/$f.before-restore"
    done < <(tar -tzf "$1")
    tar -xzf "$1" -C "$DATA_DIR"
}

start_saved_image() {   # put the image saved by save_recovery back in place and start it
    local name
    read -r name _ <"$SAVED_IMAGE_FILE" 2>/dev/null || return 1
    [ -n "$name" ] && docker image inspect "$SAVED_IMAGE" >/dev/null 2>&1 || return 1
    docker tag "$SAVED_IMAGE" "$name" &&
        (cd "$HERE" && docker compose up -d --no-build --force-recreate "$CONTAINER")
}

# recover OLD_COMMIT REASON: the update failed, so put back the version that worked: its code, its
# image and the settings from just before. Called once; it never starts another update.
recover() {
    local old=$1 reason=$2 code_back=1 how="" backup failed_step=$STEP
    err "$reason"
    say "Going back to the version that was running before"
    write_status updating "The update failed; going back to the version that worked" recover
    if [ -s "$PREV_BRANCH_FILE" ]; then      # a branch switch: back to the branch (and commit) it left
        local pb pc
        read -r pb pc <"$PREV_BRANCH_FILE" || true
        if [ -n "$pb" ] && g checkout --quiet "$pb"; then old=${pc:-$old}; rm -f "$PREV_BRANCH_FILE"
            BRANCH=$pb; UPSTREAM=$(g rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true); fi
    fi
    if [ -n "$old" ] && [ "$old" != "$(g rev-parse HEAD)" ]; then
        g reset --keep "$old" || code_back=0
    fi
    if start_saved_image; then
        how="the saved image"
    elif (cd "$HERE" && docker compose up -d --build "$CONTAINER"); then
        how="a rebuild of the old code"
    fi
    backup=$(cat "$STATE_DIR/last-backup" 2>/dev/null || true)
    # Only when the new version ran (it failed at "start"): after a failed build the old container
    # kept running, so nothing was migrated and changes made meanwhile in the dashboard must stay.
    if [ "$failed_step" = start ] && [ -n "$how" ] && [ -n "$old" ] && [ -n "$backup" ] && [ -f "$backup" ]; then
        restore_settings "$backup" || warn "could not restore the settings from $backup"
    fi
    BEHIND=$(g rev-list --count "HEAD..${UPSTREAM:-HEAD}" 2>/dev/null || echo 0)
    STEP=$failed_step                  # the dashboard marks the step that failed
    if [ -n "$how" ] && [ "$code_back" -eq 1 ] && healthy; then
        write_status failed "The update failed ($reason). GPU Shepherd went back to the version that was running before ($(g log -1 --format=%h HEAD)) and is working. Nothing was lost; see the log for what went wrong."
        say "Recovered: GPU Shepherd is running $(g log -1 --format='%h from %cs' HEAD) again, from $how."
        echo "    The update is still available; try again later, or report the error above."
        exit 1
    fi
    write_status failed "The update failed ($reason), and going back automatically did not work either. On the server run: sudo $HERE/update.sh --rollback (see Recovery in the README)."
    err "going back automatically did not work either. Try, in this order:
         sudo $HERE/update.sh --rollback             # previous version, from the saved image
         sudo $HERE/update.sh --restore-settings     # settings from just before the update
         sudo docker compose -f $HERE/compose.yaml logs $CONTAINER
       Your data folder ($DATA_DIR) is never deleted by updates."
    exit 1
}

# Older compose.yaml files mount only the data folder, so GPU Shepherd can't see folders moved to
# another disk from Settings > Storage. Add /mnt (where it mounts drives and moves folders to) at
# the same path, once, right after the data folder's line. Nothing else in the file is touched.
mount_mnt() {
    local f="$HERE/compose.yaml"
    grep -Eq '^[[:space:]]*-[[:space:]]*"?/mnt:/mnt' "$f" && return 0
    [ -n "$DATA_DIR" ] || return 0
    local d; d=$(printf '%s' "$DATA_DIR" | sed 's/[][\\.*^$#]/\\&/g')   # a dot in the path is a dot, not "any character"
    if grep -Eq "^[[:space:]]*-[[:space:]]*\"?$d:$d" "$f" \
            && sed -i.before-mnt "\#^[[:space:]]*-[[:space:]]*\"\?$d:$d#{
                p
                s#^\([[:space:]]*-[[:space:]]*\).*#\1/mnt:/mnt:rslave   \# disks under /mnt, so moved folders stay visible#
            }" "$f" && grep -Eq '^[[:space:]]*-[[:space:]]*/mnt:/mnt' "$f"; then
        say "Added /mnt to compose.yaml, so GPU Shepherd sees folders moved to other disks (old file: compose.yaml.before-mnt)"
    else
        warn "could not add /mnt to compose.yaml; to let GPU Shepherd see folders moved to other disks, add
         - /mnt:/mnt:rslave
         under volumes by hand (see compose.example.yaml)"
    fi
}

rebuild() {   # rebuild OLD_COMMIT: rebuild and restart GPU Shepherd, then wait for its web UI
    local old=$1 new
    new=$(g rev-parse HEAD)
    if [ ! -f "$HERE/compose.yaml" ]; then
        write_status "done" "Updated the files. There is no compose.yaml yet, so nothing was rebuilt."
        warn "there is no compose.yaml here, so GPU Shepherd was not rebuilt. Run: sudo ./install.sh"
        return 0
    fi
    write_status updating "Rebuilding GPU Shepherd" rebuild
    if [ -n "$old" ] && [ "$old" != "$new" ] && ! g diff --quiet "$old" "$new" -- compose.example.yaml 2>/dev/null; then
        warn "compose.example.yaml changed. Your compose.yaml is kept as it is; compare them with:
         git -C $HERE diff ${old:0:12} ${new:0:12} -- compose.example.yaml"
    fi
    mount_mnt
    # Before the rebuild, so that if it ever has to reload systemd, the new container isn't the one
    # that loses its GPUs.
    refresh_update_units
    unlock_service
    nvdriver_service
    say "Rebuilding and restarting GPU Shepherd (your instances keep running)"
    # A failed build leaves the old container running; a new one that doesn't answer is replaced
    # by the old one again. Either way the clone goes back to the old code too.
    (cd "$HERE" && docker compose up -d --build "$CONTAINER") || recover "$old" "the rebuild failed"
    write_status updating "Starting the new version and waiting for the dashboard" start
    healthy || recover "$old" "GPU Shepherd did not start on port $PORT"
    tidy_images
    write_status "done" "GPU Shepherd $(version_at HEAD) is running ($(g log -1 --format='%h, %cs' HEAD))."
    say "GPU Shepherd $(version_at HEAD) is running $(g log -1 --format='%h from %cs: %s' HEAD)"
    if [ -n "$old" ] && [ "$old" != "$new" ]; then
        echo "    Something wrong? Go back to the previous version with: sudo $HERE/update.sh --rollback"
    fi
}

# After pulling, the new update.sh finishes the job, so a fix to the rebuild steps applies at once.
if [ -n "$FINISH" ]; then
    BRANCH=$(g symbolic-ref --short -q HEAD || true)
    UPSTREAM=$(g rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)
    BEHIND=0; AHEAD=0; LATEST=$(g rev-parse HEAD)
    rebuild "$FINISH"
    exit 0
fi

# --------------------------------------------------------------------------- rollback

if [ "$ROLLBACK" -eq 1 ]; then
    prev=$(cat "$PREVIOUS" 2>/dev/null || true)
    [ -n "$prev" ] || { err "there is no earlier version to go back to (no update has run here yet)"; exit 1; }
    g cat-file -e "$prev^{commit}" 2>/dev/null || { err "the previous version ($prev) is no longer in this clone"; exit 1; }
    cur=$(g rev-parse HEAD)
    if [ -s "$PREV_BRANCH_FILE" ]; then      # the last change was --branch: go back to the branch it left
        read -r pb _ <"$PREV_BRANCH_FILE" || true
        say "Going back from branch $(g symbolic-ref --short -q HEAD) to branch $pb"
        ask_yes "Go back and rebuild?" || { echo "Nothing was changed."; exit 2; }
        g checkout --quiet "$pb" || { err "could not switch back to $pb: you changed files the other branch also changes"; exit 1; }
        rm -f "$PREV_BRANCH_FILE"
        prev=$(g rev-parse HEAD)
    else
        [ "$cur" != "$prev" ] || { say "Already on the previous version ${prev:0:12}"; exit 0; }
        say "Going back from $(g log -1 --format='%h (%cs)' "$cur") to $(g log -1 --format='%h (%cs)' "$prev")"
        ask_yes "Go back and rebuild?" || { echo "Nothing was changed."; exit 2; }
        # --keep refuses (and changes nothing) if it would overwrite a file you edited.
        g reset --keep "$prev" || { err "could not go back: you changed files the older version also changes"; exit 1; }
        echo "$cur" >"$PREVIOUS"           # rolling back again returns to where we were
    fi
    BRANCH=$(g symbolic-ref --short -q HEAD || true)
    UPSTREAM=$(g rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)
    BEHIND=$(g rev-list --count "HEAD..$UPSTREAM" 2>/dev/null || echo 0); AHEAD=0
    LATEST=$(g rev-parse "$UPSTREAM" 2>/dev/null || true)
    saved_commit=$(cut -d' ' -f2 "$SAVED_IMAGE_FILE" 2>/dev/null || true)
    if [ "$saved_commit" = "$prev" ] && start_saved_image && healthy; then
        # the image kept from before the update: no rebuild, works offline and with a broken build
        write_status "done" "Went back to $(g log -1 --format='%h (%cs)' HEAD)."
        say "GPU Shepherd is running $(g log -1 --format='%h from %cs: %s' HEAD) again (the saved image)"
    else
        rebuild ""
    fi
    echo "    Settings from before the update, if you need them: sudo $HERE/update.sh --restore-settings"
    echo "    The next  sudo ./update.sh  updates to the latest version again."
    exit 0
fi

# --------------------------------------------------------------------------- restore settings

if [ "$RESTORE" -eq 1 ]; then
    backup=$(cat "$STATE_DIR/last-backup" 2>/dev/null || true)
    [ -n "$RESTORE_FILE" ] && backup=$RESTORE_FILE
    [ -n "$backup" ] && [ -f "$backup" ] || { err "no settings backup found in $BACKUPS (one is made before every update)"; exit 1; }
    say "Settings backups (newest first):"
    find "$BACKUPS" -name 'settings-*.tar.gz' -printf '%T@ %p\n' 2>/dev/null | sort -rn | cut -d' ' -f2- | sed 's/^/    /'
    say "Restoring $backup: settings.yaml, instances/ and catalogs/ as they were then"
    echo "    Your current files are kept next to them as *.before-restore. Instances you added since"
    echo "    stay; restart the instances whose settings changed."
    ask_yes "Restore?" || { echo "Nothing was changed."; exit 2; }
    restore_settings "$backup"
    say "Restored. The dashboard shows the restored settings at once."
    exit 0
fi

# --------------------------------------------------------------------------- check

git_err=$(g rev-parse --git-dir 2>&1 >/dev/null) || fail "git can't read $HERE as $OWNER: $git_err"
BRANCH=$(g symbolic-ref --short -q HEAD || true)
[ -n "$BRANCH" ] || fail "this clone is not on a branch (detached HEAD), so there is nothing to follow.
       Switch to one first, e.g.:  git -C $HERE switch main"
UPSTREAM=$(g rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)
[ -n "$UPSTREAM" ] || fail "branch $BRANCH does not follow a remote branch. Set one with:
       git -C $HERE branch --set-upstream-to=origin/$BRANCH"
REMOTE=${UPSTREAM%%/*}

# what the dashboard shows while this runs: an update it asked for, or a check
RUN_STATE=checking
[ "$FROM_DASHBOARD" -eq 1 ] && [ "$CHECK" -eq 0 ] && RUN_STATE=updating
BEHIND=$(g rev-list --count "HEAD..$UPSTREAM" 2>/dev/null || echo 0)     # as of the last check
write_status "$RUN_STATE" "Checking for updates" check
info "Checking for updates ($UPSTREAM)"
fetch_err=$(g fetch --quiet "$REMOTE" 2>&1) || {
    if printf '%s' "$fetch_err" | grep -qiE 'authentication|could not read username|terminal prompts disabled|403|401|not found'; then
        if [ -s "$CREDENTIALS" ]; then
            fail "GitHub refused the saved token for $(token_user) ($fetch_err). It may have expired or not cover this repository: save a new one in Settings > Private repository, or with  sudo $HERE/update.sh --set-token <user>"
        fi
        fail "could not download updates from '$REMOTE': the repository needs a login ($fetch_err). For a private repository, save a GitHub access token in Settings > Private repository, or with  sudo $HERE/update.sh --set-token <your GitHub user>"
    fi
    fail "could not download updates from '$REMOTE': ${fetch_err:-no details} (offline?)"
}
LATEST=$(g rev-parse "$UPSTREAM")
BEHIND=$(g rev-list --count "HEAD..$UPSTREAM")
AHEAD=$(g rev-list --count "$UPSTREAM..HEAD")
LOCAL_CHANGES=$(g status --porcelain --untracked-files=no | cut -c4-)

# Follow another branch (--branch, or the dashboard's branch picker): switch the clone to it. The
# rest of the run is the normal update, which rebuilds the image from the new code.
if [ -n "$SWITCH_TO" ] && [ "$SWITCH_TO" != "$BRANCH" ]; then
    case "$SWITCH_TO" in -*|*..*|*//*|*.lock|*@\{*) fail "'$SWITCH_TO' is not a usable branch name" ;; esac
    g show-ref --verify --quiet "refs/remotes/$REMOTE/$SWITCH_TO" || fail "there is no branch '$SWITCH_TO' on '$REMOTE'"
    [ -z "$LOCAL_CHANGES" ] || fail "you changed files in $HERE, so the branch was not switched. Run  sudo ./update.sh --stash  first, or undo them."
    if [ "$CHECK" -eq 0 ]; then        # ask before the clone is touched, so "no" really changes nothing
        echo
        ask_yes "Switch from $BRANCH to $SWITCH_TO and rebuild GPU Shepherd?" || { echo "Nothing was changed."; exit 2; }
        ASKED=1
    fi
    say "Switching from $BRANCH to $SWITCH_TO"
    save_recovery
    write_status updating "Switching to branch $SWITCH_TO" download
    mkdir -p "$STATE_DIR" 2>/dev/null || true
    echo "$BRANCH $(g rev-parse HEAD)" >"$PREV_BRANCH_FILE"
    g rev-parse HEAD >"$PREVIOUS"
    if g show-ref --verify --quiet "refs/heads/$SWITCH_TO"; then
        g checkout --quiet "$SWITCH_TO" && g branch --quiet --set-upstream-to="$REMOTE/$SWITCH_TO" "$SWITCH_TO"
    else
        g checkout --quiet -b "$SWITCH_TO" --track "$REMOTE/$SWITCH_TO"
    fi || { g checkout --quiet "$BRANCH" 2>/dev/null; rm -f "$PREV_BRANCH_FILE"; fail "could not switch to branch $SWITCH_TO. Nothing was changed."; }
    BRANCH=$SWITCH_TO
    UPSTREAM="$REMOTE/$SWITCH_TO"
    LATEST=$(g rev-parse "$UPSTREAM")
    BEHIND=$(g rev-list --count "HEAD..$UPSTREAM")
    AHEAD=$(g rev-list --count "$UPSTREAM..HEAD")
elif [ "$ROLLBACK" -eq 0 ] && [ "$CHECK" -eq 0 ]; then
    rm -f "$PREV_BRANCH_FILE"        # an ordinary update: going back means this version, not a branch
fi

if [ "$BEHIND" -eq 0 ]; then
    if [ "$CHECK" -eq 1 ] || [ "$REBUILD" -eq 0 ]; then
        write_status idle "Up to date."
        info "Up to date: $(version_at HEAD) ($(g log -1 --format='%h from %cs: %s' HEAD))"
        [ "$REBUILD" -eq 0 ] && [ "$CHECK" -eq 0 ] && echo "    (sudo ./update.sh --rebuild rebuilds it anyway)"
        exit 0
    fi
    save_recovery
    rebuild ""
    exit 0
fi

new_version=$(version_at "$UPSTREAM")
if [ -n "$new_version" ] && [ "$new_version" != "$(version_at HEAD)" ]; then
    say "Version $new_version is available (you have $(version_at HEAD)). $BEHIND new change(s) on $UPSTREAM:"
else
    say "$BEHIND new change(s) on $UPSTREAM:"
fi
g log --format='    %h %cs  %s' -n "$MAX_LISTED" "HEAD..$UPSTREAM"
[ "$BEHIND" -le "$MAX_LISTED" ] || echo "    ... and $((BEHIND - MAX_LISTED)) more"
echo "    What changed, version by version:  git -C $HERE show $UPSTREAM:CHANGELOG.md | less"

# the dashboard shows "update available" unless it asked for this update, which carries on below
[ "$RUN_STATE" = updating ] || write_status idle "An update is available."
if [ "$CHECK" -eq 1 ]; then
    echo "    Update with: sudo $HERE/update.sh"
    exit 10
fi

# --------------------------------------------------------------------------- update

if [ "$AHEAD" -gt 0 ]; then
    fail "this clone has $AHEAD commit(s) of its own that $UPSTREAM doesn't have, so it can't simply
       move forward. Combine them yourself (e.g. git -C $HERE pull --rebase), then run this again."
fi
stashed=0
if [ -n "$LOCAL_CHANGES" ]; then
    if [ "$STASH" -eq 0 ]; then
        printf '%s\n' "$LOCAL_CHANGES" | sed 's/^/      /' >&2
        fail "you changed these files in $HERE, and the update could overwrite them. Either
       run  sudo ./update.sh --stash  (they are set aside and put back after the update), or undo
       them with  git -C $HERE checkout -- <file>. Your compose.yaml and data folder are not affected."
    fi
fi

if [ "$ASKED" -eq 0 ]; then
    echo
    ask_yes "Update now and rebuild GPU Shepherd?" || { echo "Nothing was changed."; exit 2; }
fi

if [ -n "$LOCAL_CHANGES" ]; then
    say "Setting your changes aside"
    g stash push --quiet -m "update.sh $(date -u +%Y-%m-%dT%H:%M:%SZ)" || fail "could not set your changes aside"
    stashed=1
fi

OLD=$(g rev-parse HEAD)
save_recovery
write_status updating "Downloading the new version" download
if ! g merge --ff-only --quiet "$UPSTREAM"; then
    [ "$stashed" -eq 0 ] || g stash pop --quiet || true
    fail "could not move to $UPSTREAM (see above). Nothing was changed."
fi
mkdir -p "$STATE_DIR" 2>/dev/null && echo "$OLD" >"$PREVIOUS" || true
say "Updated from $(g log -1 --format=%h "$OLD") to $(g log -1 --format='%h (%cs)' HEAD)"

if [ "$stashed" -eq 1 ]; then
    if g stash pop --quiet; then
        say "Put your changes back"
    else
        warn "your changes clash with the update. They are kept in git's stash: see them with
         git -C $HERE stash show -p    and drop them with    git -C $HERE stash drop"
        g reset --hard --quiet HEAD       # the clash only; your changes are still in the stash
    fi
fi

# Hand over to the update.sh we just downloaded for the rest. It does the rebuild and any going
# back, so if it can't even be read, go back to the old code now (nothing was rebuilt yet).
if ! bash -n "$HERE/update.sh" 2>/dev/null || ! grep -q -- '--finish)' "$HERE/update.sh"; then
    g reset --keep "$OLD" || true
    fail "the new update.sh is broken, so the update was undone and nothing was rebuilt. GPU Shepherd keeps running $(g log -1 --format=%h HEAD); try again later."
fi
next=(--finish "$OLD")
[ "$QUIET" -eq 0 ] || next+=(--quiet)
exec bash "$HERE/update.sh" "${next[@]}"    # through bash: works without the file's exec bit
