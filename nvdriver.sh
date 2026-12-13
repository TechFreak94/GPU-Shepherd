#!/usr/bin/env bash
# GPU Shepherd's helper for nvdriver (https://github.com/QuixiAI/nvdriver), an EXPERIMENTAL,
# optional extra. nvdriver is a community-built, open-source replacement for NVIDIA's own kernel
# driver (nvidia.ko), written in Rust. NVIDIA's CUDA libraries and nvidia-smi stay as they are.
# It lifts some of the limits NVIDIA's driver puts on GeForce cards, such as peer-to-peer copies
# between cards. It is very young and barely tested on GeForce cards, so this script swaps it in
# at boot only, and only on the normal boot entries, with a way back at every step.
#
#   sudo ./nvdriver.sh --check            # what this machine has; changes nothing
#   sudo ./nvdriver.sh --nvidia-driver    # replace NVIDIA's driver with the version nvdriver needs
#   sudo ./nvdriver.sh --install          # build and install the pinned nvdriver (not used yet)
#   sudo ./nvdriver.sh --on               # use nvdriver from the next boot
#   sudo ./nvdriver.sh --off              # NVIDIA's own driver from the next boot (the rollback)
#   sudo ./nvdriver.sh --uninstall        # --off, then remove what --install added
#   sudo ./nvdriver.sh --install-service  # let the dashboard (Settings > Experimental) do the above
#
# nvdriver only replaces NVIDIA's kernel module: NVIDIA's libraries (libcuda, nvidia-smi) and firmware
# stay, and they must be the one version nvdriver was written for (NVD_NVIDIA below). --nvidia-driver
# puts that version in place of the distribution's driver: it downloads NVIDIA's own installer for
# exactly that version, removes the distribution's driver packages, and installs it with DKMS (so
# its kernel module, the fallback, follows kernel updates). apt is then told not to install the
# distribution's driver over it, and unattended-upgrades leaves the kernel alone while nvdriver is
# installed (nvidia_rs is built for one kernel). If NVIDIA's installer fails, the removed packages
# are put back. The new version is used from the next boot.
#
# How the switch works: --install builds nvidia_rs.ko for the running kernel and adds a modprobe
# rule that keeps it from loading by itself. --on adds  gpu_shepherd.nvdriver=1  to the normal
# boot entries (GRUB_CMDLINE_LINUX_DEFAULT, or grubby). On a boot with that option, the same rule
# keeps NVIDIA's nvidia.ko out, and this script's boot service loads nvidia_rs before Docker starts.
# Safety nets, because a driver that goes wrong can hang the machine or leave it without GPUs:
#   - only the nvdriver commit pinned below is built, from a folder only root can write;
#   - GRUB's "Advanced options > recovery mode" always boots with NVIDIA's driver, and a boot
#     that skipped the option (recovery mode, or the option deleted with 'e' in GRUB) turns it off;
#   - the first boot with nvdriver has 10 minutes to show nvidia_rs driving every NVIDIA card and
#     nvidia-smi seeing every GPU. If that boot dies first, the next boot goes back to NVIDIA's
#     driver at once; if the check fails, the boots after it do;
#   - nvidia_rs failing to load, or not being built for a new kernel, loads NVIDIA's driver instead.
# Exit status: 0 done, 1 an error.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=("$@")

# The nvdriver version GPU Shepherd installs, and the NVIDIA driver it works with (its kernel side
# must match NVIDIA's libraries exactly). Moving the pin is a reviewed change to this file.
NVD_REPO=https://github.com/QuixiAI/nvdriver.git
NVD_COMMIT=f817744f57a5fdf05883d47c5ab4581c37d3b45e
NVD_VERSION=2026-12-02
NVD_NVIDIA=580.178.04
NVD_NVIDIA_URL=https://download.nvidia.com/XFree86       # NVIDIA's own installers: Linux-<arch>/<version>/

T=${NVDRIVER_TEST_ROOT:-}                    # tests only: a pretend machine in this folder
UNIT=gpu-shepherd-nvdriver
UNIT_DIR=$T/etc/systemd/system
HOST_DIR=$T/var/lib/gpu-shepherd-nvdriver   # root only: the source, Rust, the safety state
SRC="$HOST_DIR/src"
RUST="$HOST_DIR/rust"
BUILT_FILE="$HOST_DIR/built"                # line 1 commit, line 2 kernel
STATE_FILE="$HOST_DIR/state"                # line 1 state, line 2 boot id, line 3 note
BIND="$HOST_DIR/bind_dev_nodes.sh"
GRUB_DEFAULT_FILE=$T/etc/default/grub
GRUB_DROPIN=$T/etc/default/grub.d/99-gpu-shepherd-nvdriver.cfg
UNLOCK_DROPIN=$T/etc/default/grub.d/99-gpu-shepherd-unlock.cfg
MODPROBE_CONF=$T/etc/modprobe.d/gpu-shepherd-nvdriver.conf
UDEV_RULES=$T/etc/udev/rules.d/70-gpu-shepherd-nvdriver.rules
PCI_DIR=$T/sys/bus/pci/devices
RUN_DIR=$T/run/gpu-shepherd-nvdriver        # "load" or "stock": what this boot chose (real path in the modprobe rule)
LOCK_FILE=$T/run/gpu-shepherd-nvdriver.lock
DRIVER_FILE="$HOST_DIR/nvidia-driver"      # line 1 the NVIDIA version installed here, line 2 the packages it replaced
APT_PIN=$T/etc/apt/preferences.d/gpu-shepherd-nvdriver      # keeps the distribution's driver off while ours is in
KERNEL_HOLD=$T/etc/apt/apt.conf.d/52gpu-shepherd-nvdriver   # unattended-upgrades: no new kernel while nvdriver is installed
FLAG=gpu_shepherd.nvdriver=1
STOCK_MODULES="nvidia nvidia_uvm nvidia_modeset nvidia_drm"
NVD_MODULES="nvidia_rs nvidia_rs_modeset nvidia_rs_drm nvidia_rs_peermem"
CONFIRM_AFTER=10min

ACTION=""
QUIET=0
FROM_DASHBOARD=0

usage() {
    cat <<EOF
Usage: sudo ./nvdriver.sh ACTION

EXPERIMENTAL. Installs nvdriver ($NVD_VERSION, ${NVD_COMMIT:0:12}), a community replacement for NVIDIA's
kernel driver, and switches between it and NVIDIA's own driver. Every switch takes effect at the next reboot.

  --check              show the cards, what is installed and what the next boot uses; changes nothing
  --nvidia-driver      replace NVIDIA's driver with $NVD_NVIDIA, the version nvdriver needs (used from the next boot)
  --install            build and install nvdriver for the running kernel (not used until --on)
  --on                 use nvdriver from the next boot
  --off                use NVIDIA's own driver from the next boot (the rollback)
  --uninstall          --off, and remove what --install added
  --install-service    let the dashboard ask for these (a small systemd service, like update.sh's)
  --remove-service     remove that service again (the boot service stays while nvdriver is installed)
  -q, --quiet          print less
  -h, --help           show this help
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
# files. So unit files are only rewritten when they change, and the links are made before a reload.
# (update.sh and gpu-unlock.sh have the same helpers.)
UDEV_RULE=$T/etc/udev/rules.d/71-nvidia-dev-char.rules
UNITS_CHANGED=0
put_unit() {   # put_unit FILE < text: write a unit file only if it is new or different
    local new; new=$(cat)
    if [ ! -f "$1" ] || [ "$(cat "$1")" != "$new" ]; then
        mkdir -p "$(dirname "$1")"
        printf '%s\n' "$new" >"$1"
        UNITS_CHANGED=1
    fi
}
keep_gpus_through_reload() {
    have nvidia-ctk || return 0
    grep -qi microsoft /proc/version 2>/dev/null && return 0
    nvidia-ctk system create-dev-char-symlinks --create-all >/dev/null 2>&1 || true
    [ -f "$UDEV_RULE" ] || [ -f "$T/lib/udev/rules.d/71-nvidia-dev-char.rules" ] || {
        mkdir -p "$(dirname "$UDEV_RULE")" &&
        printf '%s\n' "# Written by GPU Shepherd: keeps containers' GPUs through a systemd reload" \
            "ACTION==\"add\", DEVPATH==\"/bus/pci/drivers/nvidia\", RUN+=\"$(command -v nvidia-ctk) system create-dev-char-symlinks --create-all\"" \
            >"$UDEV_RULE"
    } 2>/dev/null || true
}
reload_units() {
    keep_gpus_through_reload
    systemctl daemon-reload
    UNITS_CHANGED=0
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check|--install|--on|--off|--uninstall|--install-service|--remove-service|--boot|--confirm)
                          ACTION=${1#--}; shift ;;
        --nvidia-driver)  ACTION=driver; shift ;;
        --from-dashboard) FROM_DASHBOARD=1; shift ;;
        -q|--quiet)       QUIET=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                usage >&2; err "unknown option: $1"; exit 1 ;;
    esac
done
[ -n "$ACTION" ] || [ "$FROM_DASHBOARD" -eq 1 ] || { usage; exit 0; }

if [ "$(id -u)" -ne 0 ] && [ -z "$T" ]; then
    have sudo || { err "run this as root"; exit 1; }
    exec sudo -- "$HERE/$(basename "$0")" "${ARGS[@]}"
fi

# The data folder comes from compose.yaml, like install.sh, update.sh and gpu-unlock.sh. The
# dashboard and this script talk through files there (the same path inside the container):
#   status.json  written here after every action and at boot (see write_status)
#   request      written by the dashboard: one line, check/install/on/off/uninstall
#   log.txt      the output of the last action the dashboard asked for
#
# compose.yaml's data folder (KEY: value or - KEY=value, with or without quotes or a trailing
# comment), read the same way as in update.sh. Empty when not found.
compose_data_dir() {
    sed -n -E "s/^[[:space:]]*(-[[:space:]]*)?[\"']?SHEPHERD_DATA_DIR[[:space:]]*[:=][[:space:]]*//p" "$1" | head -n 1 |
        sed -E "s/[[:space:]]+#.*\$//; s/[[:space:]]+\$//; s/^[\"']//; s/[\"']\$//"
}
DATA_DIR=""
if [ -f "$HERE/compose.yaml" ]; then
    DATA_DIR=$(compose_data_dir "$HERE/compose.yaml")
fi
DATA_DIR=${DATA_DIR:-/opt/gpu-shepherd}
SHARED="$DATA_DIR/nvdriver"
STATUS="$SHARED/status.json"
REQUEST="$SHARED/request"
LOG="$SHARED/log.txt"

json_str() {
    local s=${1//\\/\\\\}
    s=${s//\"/\\\"}; s=${s//$'\t'/ }; s=${s//$'\r'/}; s=${s//$'\n'/\\n}
    s=${s//[[:cntrl:]]/}
    printf '"%s"' "$s"
}
json_bool() { if "$@"; then echo true; else echo false; fi; }

# --------------------------------------------------------------------------- what this machine has

kernel() { uname -r; }

nvidia_cards() {   # PCI address and device id of every NVIDIA display or 3D card, one per line
    local d
    for d in "$PCI_DIR"/*; do
        [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
        case "$(cat "$d/class" 2>/dev/null)" in 0x0300*|0x0302*) ;; *) continue ;; esac
        printf '%s %s\n' "$(basename "$d")" "$(sed 's/^0x//' "$d/device")"
    done
}
card_driver() { basename "$(readlink "$PCI_DIR/$1/driver" 2>/dev/null)" 2>/dev/null || true; }

active() { tr ' ' '\n' <"$T/proc/cmdline" | grep -qxF "$FLAG"; }     # this boot asked for nvdriver
loaded() { [ -d "$T/sys/module/nvidia_rs" ]; }
built() { modinfo nvidia_rs >/dev/null 2>&1; }                      # for the running kernel

bootloader() {
    if have update-grub && [ -f "$GRUB_DEFAULT_FILE" ]; then echo grub
    elif have grubby; then echo grubby
    else echo ""; fi
}
configured() {   # the next boot asks for nvdriver
    case "$(bootloader)" in
        grub)   grep -qF "$FLAG" "$GRUB_DROPIN" 2>/dev/null ;;
        grubby) grubby --info=DEFAULT 2>/dev/null | tr ' "' '\n\n' | grep -qxF "$FLAG" ;;
        *)      return 1 ;;
    esac
}
unlock_set() {   # gpu-unlock (the tensor unlock) is on now or from the next boot
    grep -q 'gpu_unlock\.targets=' "$T/proc/cmdline" "$UNLOCK_DROPIN" 2>/dev/null ||
        { have grubby && grubby --info=DEFAULT 2>/dev/null | grep -q 'gpu_unlock\.targets='; }
}

# The version of NVIDIA's installed libraries (libcuda): nvdriver's kernel side has to match it
# exactly. Without them, the loaded kernel module's version.
nvidia_version() {
    local v="" lib
    if have ldconfig; then
        lib=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')
        [ -z "$lib" ] || v=$(basename "$(readlink -f "$lib")" | sed -n 's/^libcuda\.so\.//p')
    fi
    [ -n "$v" ] || v=$(nvidia_loaded)
    printf '%s' "$v"
}
nvidia_loaded() {   # NVIDIA's kernel module running now (different from the libraries: reboot to finish a switch)
    [ -r "$T/sys/module/nvidia/version" ] && head -n 1 "$T/sys/module/nvidia/version" || true
}
secure_boot() { have mokutil && mokutil --sb-state 2>/dev/null | grep -qi 'SecureBoot enabled'; }

# Why the dashboard can't install or turn it on here (nothing when it can). NVIDIA's driver being
# another version is version_blocker's: --nvidia-driver fixes that one.
blocker() {
    if grep -qi microsoft "$T/proc/version" 2>/dev/null; then
        echo "This is WSL: nvdriver needs a Linux machine that boots its own kernel."
    elif [ "$(uname -m)" != x86_64 ] && [ "$(uname -m)" != aarch64 ]; then
        echo "nvdriver builds for x86_64 and arm64 machines only."
    elif [ -z "$(nvidia_cards)" ]; then
        echo "No NVIDIA cards found."
    elif [ -z "$(bootloader)" ]; then
        echo "Only GRUB (Debian, Ubuntu) and grubby (Fedora, RHEL) boot setups can be changed from here."
    elif secure_boot; then
        echo "Secure Boot is on: nvdriver's kernel module would have to be signed with a key you enroll at the machine's screen. Follow nvdriver's README to do it by hand, or turn Secure Boot off."
    elif [ -f "$T/etc/modprobe.d/nvdriver.conf" ]; then
        echo "nvdriver was set up by hand (/etc/modprobe.d/nvdriver.conf). Remove that setup first to let GPU Shepherd manage it."
    elif grep -qF "$FLAG" "$GRUB_DEFAULT_FILE" 2>/dev/null; then
        echo "/etc/default/grub already sets $FLAG by hand. Remove it there (and run update-grub) to let GPU Shepherd manage it."
    elif unlock_set; then
        echo "The tensor unlock is on. It needs NVIDIA's own driver: turn it off for every card and reboot first."
    fi
}
version_blocker() {
    local v; v=$(nvidia_version)
    if [ -z "$v" ]; then
        echo "nvdriver needs NVIDIA's driver $NVD_NVIDIA, and no NVIDIA driver was found. Replace NVIDIA's driver first."
    elif [ "$v" != "$NVD_NVIDIA" ]; then
        echo "nvdriver works with NVIDIA's driver $NVD_NVIDIA only, and this machine has $v. Replace NVIDIA's driver first."
    fi
}
# Why --nvidia-driver can't put NVIDIA's driver $NVD_NVIDIA in here (nothing when it can).
driver_blocker() {
    if active; then
        echo "This boot runs nvdriver. Go back to NVIDIA's driver and reboot first."
    elif ! have apt-get && ! have dnf; then
        echo "Only apt (Debian, Ubuntu) and dnf (Fedora, RHEL) machines can switch NVIDIA's driver from here. Install NVIDIA's driver $NVD_NVIDIA by hand."
    fi
}

# --------------------------------------------------------------------------- safety state

read_state() {   # sets ST_STATE ST_BOOT ST_NOTE
    ST_STATE=off; ST_BOOT=""; ST_NOTE=""
    [ -f "$STATE_FILE" ] || return 0
    { read -r ST_STATE; read -r ST_BOOT; read -r ST_NOTE; } <"$STATE_FILE" || true
    ST_STATE=${ST_STATE:-off}
}
save_state() {   # save_state STATE BOOT NOTE
    mkdir -p "$HOST_DIR"; chmod 700 "$HOST_DIR"
    printf '%s\n%s\n%s\n' "$1" "$2" "$3" >"$STATE_FILE.tmp"
    mv -f "$STATE_FILE.tmp" "$STATE_FILE"
}
boot_id() { cat "$T/proc/sys/kernel/random/boot_id" 2>/dev/null || echo unknown; }
read_built() {   # sets BUILT_COMMIT BUILT_KERNEL
    BUILT_COMMIT=""; BUILT_KERNEL=""
    [ -f "$BUILT_FILE" ] || return 0
    { read -r BUILT_COMMIT; read -r BUILT_KERNEL; } <"$BUILT_FILE" || true
}
installed() { [ -f "$BUILT_FILE" ]; }
driver_replaced() { [ -f "$DRIVER_FILE" ]; }      # this script installed NVIDIA's driver (and it is still there)

# --------------------------------------------------------------------------- status for the dashboard

RUN=idle
RUN_MSG=""
write_status() {
    forget_removed_driver
    [ -d "$DATA_DIR" ] || return 0
    mkdir -p "$SHARED"
    read_state
    read_built
    local cards="" first=1 pci id name
    while read -r pci id; do
        [ -n "$pci" ] || continue
        name=$({ lspci -s "$pci" 2>/dev/null || true; } | sed 's/^[^:]*:[^:]*: //' | head -n 1)
        [ "$first" -eq 1 ] || cards+=","
        first=0
        cards+="{\"pci\":$(json_str "$pci"),\"device\":$(json_str "$id"),\"name\":$(json_str "$name"),\"driver\":$(json_str "$(card_driver "$pci")")}"
    done < <(nvidia_cards)
    local service=false
    have systemctl && systemctl is-enabled --quiet "$UNIT-request.path" 2>/dev/null && service=true
    {
        printf '{"checked_at":%s,"run":%s,"message":%s,' "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")" \
            "$(json_str "$RUN")" "$(json_str "$RUN_MSG")"
        printf '"installed":%s,"built":%s,"built_commit":%s,"built_kernel":%s,"kernel":%s,' \
            "$(json_bool installed)" "$(json_bool built)" "$(json_str "$BUILT_COMMIT")" "$(json_str "$BUILT_KERNEL")" \
            "$(json_str "$(kernel)")"
        printf '"version":%s,"commit":%s,"nvidia_needed":%s,"nvidia_version":%s,' "$(json_str "$NVD_VERSION")" \
            "$(json_str "$NVD_COMMIT")" "$(json_str "$NVD_NVIDIA")" "$(json_str "$(nvidia_version)")"
        printf '"source":%s,"bootloader":%s,"blocker":%s,"service":%s,' "$( [ -d "$SRC/.git" ] && echo true || echo false)" \
            "$(json_str "$(bootloader)")" "$(json_str "$(blocker)")" "$service"
        printf '"nvidia_loaded":%s,"driver_blocker":%s,"driver_replaced":%s,' "$(json_str "$(nvidia_loaded)")" \
            "$(json_str "$(driver_blocker)")" "$(json_bool driver_replaced)"
        printf '"active":%s,"configured":%s,"loaded":%s,"state":%s,"note":%s,"repo":%s,"cards":[%s]}\n' \
            "$(json_bool active)" "$(json_bool configured)" "$(json_bool loaded)" "$(json_str "$ST_STATE")" \
            "$(json_str "$ST_NOTE")" "$(json_str "$HERE")" "$cards"
    } >"$STATUS.tmp"
    mv -f "$STATUS.tmp" "$STATUS"
}

fail() {
    err "$1"
    RUN=failed; RUN_MSG=$1
    write_status || true
    exit 1
}

# --------------------------------------------------------------------------- the boot line

write_cmdline() {   # write_cmdline on|off
    case "$(bootloader)" in
        grub)
            if [ "$1" = on ]; then
                mkdir -p "$(dirname "$GRUB_DROPIN")"
                cat >"$GRUB_DROPIN" <<EOF
# Written by $HERE/nvdriver.sh (GPU Shepherd, Settings > Experimental). Normal boot entries only:
# GRUB's recovery mode boots with NVIDIA's own driver. Remove with: sudo $HERE/nvdriver.sh --off
GRUB_CMDLINE_LINUX_DEFAULT="\${GRUB_CMDLINE_LINUX_DEFAULT:-} $FLAG"
EOF
            else
                rm -f "$GRUB_DROPIN"
            fi
            info "Updating the boot menu"
            update-grub >/dev/null 2>&1 || fail "update-grub failed: run it yourself to see why"
            ;;
        grubby)
            grubby --update-kernel=ALL --remove-args="$FLAG" >/dev/null 2>&1 || true
            if [ "$1" = on ]; then
                grubby --update-kernel=ALL --args="$FLAG" >/dev/null || fail "grubby could not change the boot line"
            fi
            ;;
        *) [ "$1" = off ] || fail "this machine's boot setup can't be changed from here: $(blocker)" ;;
    esac
}

# rollback NOTE: NVIDIA's driver from the next boot (this boot stays as it is)
rollback() {
    warn "$1"
    write_cmdline off
    save_state off "" "$1"
}

# --------------------------------------------------------------------------- the boot-time pieces

# The modprobe rule that picks the driver. Neither driver loads by itself while the other one is
# chosen: nvidia_rs only once this boot's service chose it (/run/.../load), NVIDIA's modules only
# on a boot without the option, or once the service fell back to them (/run/.../stock).
write_modprobe_rule() {
    local m run=/run/gpu-shepherd-nvdriver
    mkdir -p "$(dirname "$MODPROBE_CONF")"
    {
        echo "# Written by $HERE/nvdriver.sh (GPU Shepherd). Removed by --uninstall."
        echo "# NVIDIA's driver, unless this boot's line has $FLAG (and the boot service did not fall back):"
        for m in $STOCK_MODULES; do
            echo "install $m { ! grep -qw $FLAG /proc/cmdline || [ -e $run/stock ]; } && /sbin/modprobe --ignore-install $m \$CMDLINE_OPTS"
        done
        echo "# nvdriver, only when the boot service chose it:"
        for m in $NVD_MODULES; do
            echo "install $m [ -e $run/load ] && /sbin/modprobe --ignore-install $m \$CMDLINE_OPTS"
        done
        echo "options nvidia_rs runtime_engines=1 pci_target=*"
    } >"$MODPROBE_CONF"
}

# Device files: nvdriver's own names, and the /dev/char links NVIDIA's libraries look up (from
# nvdriver's install.sh). The bind mounts onto /dev/nvidia* are made by the boot service.
write_udev_rules() {
    mkdir -p "$(dirname "$UDEV_RULES")"
    cat >"$UDEV_RULES" <<'EOF'
# Written by GPU Shepherd's nvdriver.sh (from nvdriver's install.sh). Removed by --uninstall.
KERNEL=="nvidia-rs-rmapi-ctl", MODE="0666", SYMLINK+="char/195:255"
KERNEL=="nvidia-rs-uvm", MODE="0666", SYMLINK+="char/504:0"
KERNEL=="nvidia-rs-modeset", MODE="0666", SYMLINK+="char/195:254"
KERNEL=="nvidia-rs-rmapi-gpu[0-9]*", MODE="0666", SYMLINK+="char/195:%n"
EOF
    have udevadm && udevadm control --reload-rules >/dev/null 2>&1 || true
}

ensure_safety_units() {
    have systemctl || return 0
    put_unit "$UNIT_DIR/$UNIT.service" <<EOF
# Written by $HERE/nvdriver.sh. Picks the driver for this boot, before Docker starts.
[Unit]
Description=GPU Shepherd: load nvdriver or NVIDIA's driver
After=local-fs.target systemd-udev-trigger.service systemd-modules-load.service
Before=docker.service containerd.service nvidia-persistenced.service nvidia-cdi-refresh.service display-manager.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/bash "$HERE/nvdriver.sh" --boot --quiet

[Install]
WantedBy=multi-user.target rescue.target
EOF
    put_unit "$UNIT_DIR/$UNIT-confirm.service" <<EOF
# Written by $HERE/nvdriver.sh.
[Unit]
Description=GPU Shepherd: check that nvdriver works on this boot

[Service]
Type=oneshot
ExecStart=/bin/bash "$HERE/nvdriver.sh" --confirm --quiet
EOF
    put_unit "$UNIT_DIR/$UNIT-confirm.timer" <<EOF
# Written by $HERE/nvdriver.sh.
[Unit]
Description=GPU Shepherd: check nvdriver $CONFIRM_AFTER after boot

[Timer]
OnBootSec=$CONFIRM_AFTER

[Install]
WantedBy=timers.target
EOF
    [ "$UNITS_CHANGED" -eq 0 ] || reload_units
    systemctl enable --no-reload "$UNIT.service" "$UNIT-confirm.timer" >/dev/null 2>&1 || warn "could not enable the boot service"
}

load_stock() {   # this boot runs NVIDIA's driver after all
    mkdir -p "$RUN_DIR"; rm -f "$RUN_DIR/load"; touch "$RUN_DIR/stock"
    loaded && return 0                 # nvidia_rs holds the cards: a reboot is the only way back
    # shellcheck disable=SC2086
    modprobe -a $STOCK_MODULES >/dev/null 2>&1 || modprobe nvidia >/dev/null 2>&1 || warn "could not load NVIDIA's driver"
    have nvidia-ctk && nvidia-ctk system create-dev-char-symlinks --create-all >/dev/null 2>&1 || true
}

load_nvdriver() {   # returns 1 (and touches nothing else) when nvidia_rs can't be loaded
    built || { NOT_LOADED="nvdriver is not built for kernel $(kernel)"; return 1; }
    mkdir -p "$RUN_DIR"; rm -f "$RUN_DIR/stock"; touch "$RUN_DIR/load"
    if ! loaded; then
        modprobe nvidia_rs >/dev/null 2>&1 || { NOT_LOADED="nvidia_rs did not load (see journalctl -k -b)"; rm -f "$RUN_DIR/load"; return 1; }
    fi
    local _ tries=60
    [ -z "$T" ] || tries=0             # tests: nothing to wait for
    for _ in $(seq 1 "$tries"); do
        [ -c "$T/dev/nvidia-rs-rmapi-ctl" ] && break
        sleep 1
    done
    if [ -x "$BIND" ]; then bash "$BIND" --bind >/dev/null 2>&1 || warn "could not bind nvdriver's device files onto /dev/nvidia*"; fi
    return 0
}

# --------------------------------------------------------------------------- actions

fetch_source() {
    have git || fail "git is not installed"
    mkdir -p "$HOST_DIR"; chmod 700 "$HOST_DIR"
    if [ ! -d "$SRC/.git" ]; then
        rm -rf "$SRC"
        info "Downloading nvdriver $NVD_VERSION"
        git clone --quiet "$NVD_REPO" "$SRC" || { rm -rf "$SRC"; fail "could not download nvdriver from $NVD_REPO (offline?)"; }
    fi
    if ! git -C "$SRC" cat-file -e "$NVD_COMMIT^{commit}" 2>/dev/null; then
        git -C "$SRC" fetch --quiet origin || fail "could not download nvdriver's pinned version"
    fi
    git -C "$SRC" checkout --quiet --force --detach "$NVD_COMMIT" 2>/dev/null ||
        fail "nvdriver's pinned version ${NVD_COMMIT:0:12} is not in its repository any more"
    git -C "$SRC" clean -fdxq
    [ "$(git -C "$SRC" rev-parse HEAD)" = "$NVD_COMMIT" ] || fail "nvdriver's source is not at the pinned version"
}

build_tools() {   # make, a C compiler, Python, kernel headers; Rust goes in $RUST, not system-wide
    local k; k=$(kernel)
    if ! have make || ! have gcc || ! have python3 || ! have curl || [ ! -d "$T/lib/modules/$k/build" ]; then
        info "Installing build tools and the kernel headers"
        if have apt-get; then
            apt-get install -y -q make gcc python3 curl "linux-headers-$k" >/dev/null || fail "could not install the build tools (make, gcc, python3, linux-headers-$k)"
        elif have dnf; then
            dnf install -y -q make gcc python3 curl "kernel-devel-$k" >/dev/null || fail "could not install the build tools (make, gcc, python3, kernel-devel-$k)"
        else
            fail "install make, gcc, python3, curl and the headers for kernel $k, then try again"
        fi
    fi
    export RUSTUP_HOME="$RUST/rustup" CARGO_HOME="$RUST/cargo"
    export PATH="$CARGO_HOME/bin:$PATH"
    if [ ! -x "$CARGO_HOME/bin/rustup" ]; then
        info "Installing Rust (in $RUST, for this build only)"
        mkdir -p "$RUST"
        curl -fsSL --proto '=https' --tlsv1.2 https://sh.rustup.rs -o "$RUST/rustup-init.sh" || fail "could not download Rust's installer"
        sh "$RUST/rustup-init.sh" -y -q --no-modify-path --profile minimal --default-toolchain none >/dev/null ||
            fail "could not install Rust"
    fi
    (cd "$SRC" && rustup toolchain install >/dev/null) || fail "could not install the Rust version nvdriver needs"
}

firmware() {   # the GSP firmware NVIDIA's package ships, where nvidia_rs looks for it
    local fwdir gsp
    for fwdir in "$T"/usr/src/nvidia*"$NVD_NVIDIA"/firmware; do
        [ -d "$fwdir" ] || continue
        for gsp in "$fwdir"/gsp_*.bin; do
            [ -r "$gsp" ] || continue
            [ -f "$T/lib/firmware/nvidia/$NVD_NVIDIA/$(basename "$gsp")" ] ||
                install -D -m 0644 "$gsp" "$T/lib/firmware/nvidia/$NVD_NVIDIA/$(basename "$gsp")"
        done
    done
}

# --------------------------------------------------------------------------- NVIDIA's driver, the version nvdriver needs

# The distribution's NVIDIA driver packages (never the Container Toolkit or CUDA), one per line.
DEB_DRIVER='^(lib)?nvidia-(driver|dkms|utils|kernel|compute-utils|headless|firmware|open|settings|persistenced|modprobe|xconfig|smi|alternative|vdpau-driver|egl-icd|vulkan-icd|support|legacy-check|installer-cleanup|suspend-common)|^libnvidia-|^lib(cuda|nvcuvid|nvoptix)[0-9]|^xserver-xorg-video-nvidia|^linux-(modules|objects|signatures)-nvidia-|^cuda-drivers|^firmware-nvidia-gsp'
RPM_DRIVER='^(akmod-nvidia|kmod-nvidia|dkms-nvidia|xorg-x11-drv-nvidia|nvidia-(driver|kmod|settings|persistenced|modprobe|xconfig|libXNVCtrl|open)|libnvidia-|cuda-drivers)'
driver_packages() {
    if have dpkg-query; then
        dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 2>/dev/null | awk '$1 == "ii" { print $2 }' |
            grep -E "$DEB_DRIVER" | grep -vE 'container|docker' || true
    elif have rpm; then
        rpm -qa --qf '%{NAME}\n' 2>/dev/null | grep -E "$RPM_DRIVER" | grep -vE 'container|docker' | sort -u || true
    fi
}
runfile_arch() { case "$(uname -m)" in aarch64) echo aarch64 ;; *) echo x86_64 ;; esac; }

# apt: the distribution's driver can't be installed over the one from NVIDIA's installer (a package
# that needs it says so instead of breaking it). unattended-upgrades never installs new packages, so
# this is for hands, and for packages that would pull a driver in.
write_apt_pin() {
    have apt-get || return 0
    mkdir -p "$(dirname "$APT_PIN")"
    cat >"$APT_PIN" <<EOF
# Written by $HERE/nvdriver.sh (GPU Shepherd, Settings > Experimental > Community NVIDIA driver).
# NVIDIA's driver $NVD_NVIDIA, the version nvdriver needs, is installed with NVIDIA's own installer,
# so apt must not install the distribution's NVIDIA driver over it. This file goes away by itself
# once that driver is removed (sudo nvidia-uninstall).
Package: /^(lib)?nvidia-(driver|dkms|utils|kernel|compute-utils|headless|firmware|open)/ /^libnvidia-(compute|gl|decode|encode|fbc|cfg|extra|common|gpucomp|ml)/ /^lib(cuda|nvcuvid|nvoptix)[0-9]/ /^linux-(modules|objects|signatures)-nvidia-/ /^xserver-xorg-video-nvidia/ /^cuda-drivers/
Pin: release *
Pin-Priority: -1
EOF
}
forget_removed_driver() {   # that driver was removed by hand (nvidia-uninstall): let apt install drivers again
    driver_replaced && ! have nvidia-uninstall || return 0
    rm -f "$DRIVER_FILE" "$APT_PIN"
}

# While nvdriver is installed, unattended-upgrades leaves the kernel alone: nvidia_rs is built for the
# running kernel, and a boot into a new one goes back to NVIDIA's driver. (update.sh reads this file
# too, so the dashboard's System updates card shows kernel updates as held.)
write_kernel_hold() {
    [ -d "$T/etc/apt/apt.conf.d" ] || return 0
    cat >"$KERNEL_HOLD" <<EOF
// Written by $HERE/nvdriver.sh (GPU Shepherd). nvdriver's kernel module is built for the running
// kernel, so unattended-upgrades leaves the kernel alone while nvdriver is installed. Install kernel
// updates when it suits you (Settings > Updates > System updates > Install everything, or sudo apt
// upgrade), then install nvdriver again. Removed with nvdriver (--uninstall).
Unattended-Upgrade::Package-Blacklist {
    "^linux-(image|headers|modules|objects|signatures|generic|lowlatency|virtual|oem)";
};
EOF
}

driver_tools() {   # what NVIDIA's installer needs to build its kernel module with DKMS
    local k; k=$(kernel)
    have make && have gcc && have dkms && [ -d "$T/lib/modules/$k/build" ] && return 0
    info "Installing build tools, DKMS and the kernel headers"
    if have apt-get; then
        apt-get install -y -q make gcc dkms pkg-config "linux-headers-$k" >/dev/null ||
            fail "could not install the build tools (make, gcc, dkms, linux-headers-$k). Nothing was changed."
    else
        dnf install -y -q make gcc dkms pkgconf-pkg-config "kernel-devel-$k" >/dev/null ||
            fail "could not install the build tools (make, gcc, dkms, kernel-devel-$k; dkms comes from EPEL on RHEL). Nothing was changed."
    fi
}

put_packages_back() {   # put_packages_back "names": best effort, after NVIDIA's installer failed
    [ -n "$1" ] || return 0
    warn "Putting the removed driver packages back"
    # shellcheck disable=SC2086
    if have apt-get; then apt-get install -y -q $1 >/dev/null 2>&1 || true
    else dnf install -y -q $1 >/dev/null 2>&1 || true; fi
}

do_driver() {
    local b v a url run removed
    b=$(blocker); [ -z "$b" ] || fail "$b"
    b=$(driver_blocker); [ -z "$b" ] || fail "$b"
    v=$(nvidia_version)
    if [ "$v" = "$NVD_NVIDIA" ]; then
        RUN_MSG="NVIDIA's driver $NVD_NVIDIA is already installed."
        say "$RUN_MSG"; return 0
    fi
    a=$(runfile_arch)
    run="$HOST_DIR/NVIDIA-Linux-$a-$NVD_NVIDIA.run"
    url="$NVD_NVIDIA_URL/Linux-$a/$NVD_NVIDIA/NVIDIA-Linux-$a-$NVD_NVIDIA.run"
    RUN=working; RUN_MSG="Replacing NVIDIA's driver ${v:-(none)} with $NVD_NVIDIA (a download and a kernel module build: several minutes)"; write_status
    say "$RUN_MSG"
    mkdir -p "$HOST_DIR"; chmod 700 "$HOST_DIR"
    if [ ! -f "$run" ] || ! sh "$run" --check >/dev/null 2>&1; then
        have curl || fail "curl is not installed"
        info "Downloading NVIDIA's driver $NVD_NVIDIA"
        curl -fsSL --proto '=https' --tlsv1.2 -o "$run.part" "$url" || { rm -f "$run.part"; fail "could not download $url (offline?). Nothing was changed."; }
        mv -f "$run.part" "$run"
        sh "$run" --check >/dev/null 2>&1 || { rm -f "$run"; fail "NVIDIA's installer did not pass its own integrity check. Nothing was changed."; }
    fi
    driver_tools
    removed=$(driver_packages | paste -sd' ' -)
    if [ -n "$removed" ]; then
        info "Removing the distribution's NVIDIA driver: $removed"
        # shellcheck disable=SC2086
        if have apt-get; then
            apt-get purge -y -q $removed >/dev/null || fail "could not remove the old driver packages (see the log). Nothing else was changed."
        else
            dnf remove -y -q $removed >/dev/null || fail "could not remove the old driver packages (see the log). Nothing else was changed."
        fi
    fi
    info "Installing NVIDIA's driver $NVD_NVIDIA"
    # The old driver keeps running until the reboot, so no test load; DKMS rebuilds the module for new kernels.
    if ! sh "$run" --silent --dkms --allow-installation-with-running-driver --skip-module-load --no-x-check \
            --no-check-for-alternate-installs --disable-nouveau --rebuild-initramfs; then
        put_packages_back "$removed"
        fail "NVIDIA's installer failed (its log: /var/log/nvidia-installer.log). The old driver packages were put back, so nothing needs a reboot."
    fi
    printf '%s\n%s\n' "$NVD_NVIDIA" "$removed" >"$DRIVER_FILE"
    write_apt_pin
    RUN_MSG="NVIDIA's driver $NVD_NVIDIA is installed and used from the next boot. Until you reboot, GPU apps that start fail with a driver version mismatch. You can install nvdriver now and reboot once for both."
    say "$RUN_MSG"
}

do_check() {
    RUN_MSG="Checked."
}

do_install() {
    local b k ko dest
    b=$(blocker); [ -z "$b" ] || fail "$b"
    b=$(version_blocker); [ -z "$b" ] || fail "$b"
    k=$(kernel)
    fetch_source
    RUN=working; RUN_MSG="Building nvdriver (this takes a while the first time: it installs Rust and the build tools)"; write_status
    say "$RUN_MSG"
    build_tools
    make -C "$SRC" modules || fail "nvdriver did not build (see the log). Nothing was changed."
    [ -f "$SRC/kernel-open/nvidia_rs.ko" ] || fail "nvdriver built, but nvidia_rs.ko is missing"
    # The rule first, so nvidia_rs can't load by itself once it is installed.
    write_modprobe_rule
    write_udev_rules
    dest="$T/lib/modules/$k/updates/gpu-shepherd-nvdriver"
    rm -rf "$dest"
    mkdir -p "$dest"
    for ko in nvidia_rs nvidia_rs_modeset nvidia_rs_drm nvidia_rs_peermem; do
        [ -f "$SRC/kernel-open/$ko.ko" ] && install -m 0644 "$SRC/kernel-open/$ko.ko" "$dest/"
    done
    depmod -a "$k" || fail "depmod failed"
    install -m 0755 "$SRC/tools/bind_dev_nodes.sh" "$BIND"
    firmware
    built || fail "nvdriver was built, but its kernel module is not there for kernel $k"
    mkdir -p "$HOST_DIR"
    printf '%s\n%s\n' "$NVD_COMMIT" "$k" >"$BUILT_FILE"
    write_kernel_hold
    ensure_safety_units
    RUN_MSG="nvdriver is installed, but not used yet: turn it on, then reboot."
    say "$RUN_MSG"
}

do_on() {
    local b; b=$(blocker); [ -z "$b" ] || fail "$b"
    b=$(version_blocker); [ -z "$b" ] || fail "$b"
    built || fail "install nvdriver first (it is not built for kernel $(kernel))"
    ensure_safety_units
    write_modprobe_rule
    write_cmdline on
    save_state armed "" "Set for the next boot."
    RUN_MSG="Reboot to switch to nvdriver. If that boot hangs, power the machine off and on, and pick Advanced options > recovery mode in the boot menu: that boot uses NVIDIA's driver and turns nvdriver off."
    say "$RUN_MSG"
}

do_off() {
    write_cmdline off
    save_state off "" "Turned off: NVIDIA's own driver from the next boot."
    if active; then RUN_MSG="NVIDIA's own driver from the next boot. Reboot to switch back."
    else RUN_MSG="nvdriver is off."; fi
    say "$RUN_MSG"
}

do_uninstall() {
    active && fail "This boot runs with nvdriver. Turn it off and reboot first, then remove it."
    do_off
    say "Removing nvdriver"
    local d
    for d in "$T"/lib/modules/*/updates/gpu-shepherd-nvdriver; do
        [ -d "$d" ] && rm -rf "$d"
    done
    depmod -a "$(kernel)" >/dev/null 2>&1 || true
    rm -f "$MODPROBE_CONF" "$UDEV_RULES" "$BIND" "$BUILT_FILE" "$KERNEL_HOLD"
    rm -rf "$SRC" "$RUST"
    if have systemctl; then
        systemctl disable --no-reload "$UNIT.service" "$UNIT-confirm.timer" >/dev/null 2>&1 || true
        rm -f "$UNIT_DIR/$UNIT.service" "$UNIT_DIR/$UNIT-confirm.service" "$UNIT_DIR/$UNIT-confirm.timer"
        reload_units
    fi
    RUN_MSG="nvdriver is removed."
    if driver_replaced; then
        RUN_MSG="$RUN_MSG NVIDIA's driver $NVD_NVIDIA stays (it works without nvdriver). To go back to your distribution's driver: sudo nvidia-uninstall, then install it with your package manager."
    fi
    say "$RUN_MSG"
}

# Early in every boot, before Docker: pick the driver, and catch boots that went wrong.
do_boot() {
    read_state
    NOT_LOADED=""
    if ! active; then
        case "$ST_STATE" in
            armed|trying|on) rollback "This boot started without nvdriver (recovery mode or an edited boot line), so it was turned off." ;;
        esac
        return 0                        # NVIDIA's driver loads as usual
    fi
    case "$ST_STATE" in
        armed)
            if load_nvdriver; then
                save_state trying "$(boot_id)" "First boot with nvdriver: checking it for $CONFIRM_AFTER."
                return 0
            fi ;;
        trying)
            if [ "$ST_BOOT" = "$(boot_id)" ] && load_nvdriver; then return 0; fi
            if [ "$ST_BOOT" != "$(boot_id)" ]; then
                rollback "The last boot with nvdriver stopped before its $CONFIRM_AFTER check, so this boot uses NVIDIA's driver and nvdriver was turned off."
                load_stock
                return 0
            fi ;;
        on)
            load_nvdriver && return 0 ;;
        *)                              # off, but the boot line still asked for it
            load_stock
            return 0 ;;
    esac
    rollback "$NOT_LOADED, so this boot uses NVIDIA's driver and nvdriver was turned off."
    load_stock
}

# 10 minutes after boot: does nvidia_rs drive every NVIDIA card, and does nvidia-smi see every GPU?
do_confirm() {
    read_state
    [ "$ST_STATE" = trying ] && [ "$ST_BOOT" = "$(boot_id)" ] || return 0
    local pci id want=0 other="" got
    while read -r pci id; do
        [ -n "$pci" ] || continue
        want=$((want + 1))
        [ "$(card_driver "$pci")" = nvidia_rs ] || other="$other $pci"
    done < <(nvidia_cards)
    if ! loaded || [ -n "$other" ]; then
        rollback "nvdriver did not take every card (${other# }), so it was turned off. Reboot to go back to NVIDIA's driver."
        return 0
    fi
    if have nvidia-smi; then
        got=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
        if [ "${got:-0}" -lt "$want" ]; then
            rollback "With nvdriver, nvidia-smi saw only ${got:-0} of $want GPUs, so it was turned off. Reboot to go back to NVIDIA's driver."
            return 0
        fi
    fi
    save_state on "$(boot_id)" "Running and checked on $(date -u +%Y-%m-%d)."
}

install_service() {
    have systemctl && [ -d "$T/run/systemd/system" ] || { err "systemd is needed for the dashboard to manage nvdriver"; exit 1; }
    [ -d "$DATA_DIR" ] || { err "$DATA_DIR does not exist yet; run install.sh first"; exit 1; }
    mkdir -p "$SHARED"
    put_unit "$UNIT_DIR/$UNIT-request.path" <<EOF
# Written by $HERE/nvdriver.sh --install-service. Remove with --remove-service.
[Unit]
Description=GPU Shepherd: watch for nvdriver requests from the dashboard

[Path]
PathExists=$REQUEST

[Install]
WantedBy=multi-user.target
EOF
    put_unit "$UNIT_DIR/$UNIT-request.service" <<EOF
# Written by $HERE/nvdriver.sh --install-service.
[Unit]
Description=GPU Shepherd: change nvdriver, as asked from the dashboard
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/bin/bash "$HERE/nvdriver.sh" --from-dashboard
EOF
    [ "$UNITS_CHANGED" -eq 0 ] || reload_units
    systemctl enable --no-reload --now "$UNIT-request.path" >/dev/null
    installed && ensure_safety_units
    write_status
    info "The dashboard can now manage nvdriver (Settings > Experimental). Remove with: sudo $HERE/nvdriver.sh --remove-service"
}

remove_service() {
    if have systemctl; then
        systemctl disable --no-reload --now "$UNIT-request.path" >/dev/null 2>&1 || true
        rm -f "$UNIT_DIR/$UNIT-request.path" "$UNIT_DIR/$UNIT-request.service"
        reload_units
    fi
    rm -f "$REQUEST"
    write_status
    info "The dashboard can no longer change nvdriver."
}

# --------------------------------------------------------------------------- main

if [ "$FROM_DASHBOARD" -eq 1 ]; then
    ACTION=$(head -n 1 "$REQUEST" 2>/dev/null | head -c 16 | tr -dc '[:lower:]' || true)
    rm -f "$REQUEST"
    mkdir -p "$SHARED"
    exec >"$LOG" 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) requested from the dashboard: ${ACTION:-nothing}"
    case "$ACTION" in check|driver|install|on|off|uninstall) ;; *) echo "unknown request; nothing done"; exit 0 ;; esac
fi

case "$ACTION" in
    install-service) install_service; exit 0 ;;
    remove-service)  remove_service; exit 0 ;;
    boot)            do_boot; write_status; exit 0 ;;
    confirm)         do_confirm; write_status; exit 0 ;;
esac

if have flock && { exec 9>"$LOCK_FILE"; } 2>/dev/null && ! flock -n 9; then
    fail "nvdriver is already being changed"
fi

RUN=working; RUN_MSG="Working on it"; write_status
case "$ACTION" in
    check)     do_check ;;
    driver)    do_driver ;;
    install)   do_install ;;
    on)        do_on ;;
    off)       do_off ;;
    uninstall) do_uninstall ;;
esac
RUN="done"
write_status
if [ "$ACTION" = check ] && [ "$QUIET" -eq 0 ] && [ "$FROM_DASHBOARD" -eq 0 ]; then
    cat "$STATUS"
fi
