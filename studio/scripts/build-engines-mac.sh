#!/bin/bash
# Provision the attached engines (oMLX, ComfyUI) for the Unsloth desktop app on macOS.
#
#   1. Create or refresh the user-side venvs:
#        omlx/          oMLX installed non-editable from the submodule with its pinned deps
#        comfyui/       ComfyUI: a venv built from the submodule's requirements.txt and
#                       studio/engines/comfyui-constraints.txt, plus src/ (an exported copy of the
#                       submodule tree, run as `bin/python src/main.py`). The venv and src/ are one
#                       swap unit. ComfyUI is not a pip package, so nothing installs the tree itself.
#                       studio/engines/comfyui-patches/*.patch are applied to that exported src/ (never
#                       the submodule); their hash is part of the comfyui marker.
#                       mac-pack/ is an exported copy of studio/engines/comfyui-mac-pack, the Apple
#                       Silicon custom node, linked into comfyui-data/custom_nodes. Its commit is part
#                       of the marker too, so it swaps and rolls back with the venv.
#   2. Write ~/.unsloth/engines/engines.toml if it is missing. An existing one is kept, but an
#      old generated file is migrated (see --migrate-config).
#
# Idempotent: work is skipped when the submodule commit recorded in
# ~/.unsloth/engines/.provisioned still matches and the outputs exist.
#
# The build fails when `git submodule status` shows a mismatch (+/-/U) or a submodule is dirty.
#
# Venvs are staged, never refreshed in place: each is built in <venv>.new, validated (imports plus
# a startup smoke test), and only then swapped in (live -> <venv>.old, .new -> live), and only
# while no engine runs from it. .provisioned is written after the swap. If an engine is running
# the staged venv waits in <venv>.new: stop the helper and run update-engines-mac.sh (which does
# this safely), or --swap-only. <venv>.old is kept for rollback (--rollback-venvs).
#
# Usage: studio/scripts/build-engines-mac.sh [--force] [--skip-venvs]
#                                            [--stage-only | --swap-only | --rollback-venvs [name...]
#                                             | --migrate-config]
#   --stage-only       build and validate the venvs in <venv>.new, do not swap
#   --swap-only        swap the venvs already staged (no build, no submodule checks)
#   --rollback-venvs   put <venv>.old back (names: omlx, comfyui; default both)
#   --migrate-config   only migrate an existing engines.toml (the full and --stage-only runs do it
#                      too; update-engines-mac.sh calls this explicitly). It removes the legacy
#                      [omlx.env] OMLX_PEER_EVICT_URLS = "http://127.0.0.1:8001" line and the
#                      retired debug switches OMLX_NAX = "1", OMLX_QWEN35_SPARSE_BOUNDARIES = "1" and
#                      OMLX_QWEN35_QMM_NAX_VARIANT = "0" (exact generated lines only), turns the old
#                      generated [comfyui] extra_args (exactly that line) into one that loads the Mac pack,
#                      and adds the two PYTORCH_MPS_*_WATERMARK_RATIO keys to [comfyui.env] when missing.
#                      The original is copied to engines.toml.bak-<timestamp> first, every change is
#                      logged, comments and other keys are preserved, and a second run is a no-op.
#                      It also appends the default [comfyui] section when the file has none.
#                      Helpers read the file when they start, so it takes effect at their next restart.
#
# Environment:
#   UNSLOTH_ENGINES_HOME     engines home (default ~/.unsloth/engines)
#   ENGINES_STAGING          staging dir for the app bundle resources
#   OMLX_EXTRAS              pip extras for oMLX, e.g. "audio,mcp" (default none)
#   OMLX_WITH_CUSTOM_KERNEL  1 (default) builds oMLX's optional Metal custom kernels;
#                            falls back to a build without them if that fails. 0 skips.
#   OMLX_PYTHON              python spec for the oMLX venv (default 3.13)
#   COMFYUI_PYTHON           python spec for the ComfyUI venv (default 3.13)
#   UNSLOTH_BUILD_COMFYUI    1 (default) builds the ComfyUI venv; 0 skips its submodule checks,
#                            staging and swap (the wrapper is still staged)
#   UNSLOTH_EXTERNAL_OMLX    1 skips the bundled oMLX venv. Use when desktop.json has
#                            external_omlx=true and oMLX is maintained independently.
#   FORCE_REPLACE_RUNNING=1  refresh a venv even while a helper is running from it
set -euo pipefail

FORCE=0 SKIP_VENVS=0 MODE=full
ROLLBACK_NAMES=()
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --skip-venvs) SKIP_VENVS=1 ;;
    --stage-only) MODE=stage ;;
    --swap-only) MODE=swap ;;
    --rollback-venvs) MODE=rollback ;;
    --migrate-config) MODE=migrate ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    omlx|comfyui)
      [ "$MODE" = rollback ] || { echo "unexpected argument: $arg" >&2; exit 2; }
      ROLLBACK_NAMES+=("$arg") ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENGINES_SRC="$REPO/studio/engines"
WRAPPERS="$SCRIPT_DIR/engines"
ENGINES_HOME="${UNSLOTH_ENGINES_HOME:-$HOME/.unsloth/engines}"
STAGING="${ENGINES_STAGING:-$REPO/studio/src-tauri/engines-staging}"
MARKER="$ENGINES_HOME/.provisioned"
BUILD_ROOT="$ENGINES_HOME/.build"
OMLX_PYTHON="${OMLX_PYTHON:-3.13}"
OMLX_EXTRAS="${OMLX_EXTRAS:-}"
OMLX_WITH_CUSTOM_KERNEL="${OMLX_WITH_CUSTOM_KERNEL:-1}"
COMFYUI_PYTHON="${COMFYUI_PYTHON:-3.13}"
BUILD_COMFYUI="${UNSLOTH_BUILD_COMFYUI:-1}"
EXTERNAL_OMLX="${UNSLOTH_EXTERNAL_OMLX:-0}"

# Submodules that are initialised, pin-checked and built. UNSLOTH_BUILD_COMFYUI=0 drops comfyui.
[ "$EXTERNAL_OMLX" = 1 ] && ENGINE_SUBMODULES=() || ENGINE_SUBMODULES=(omlx)
[ "$BUILD_COMFYUI" = 0 ] || ENGINE_SUBMODULES+=(comfyui comfyui-mac-pack)

OMLX_COMMIT=""
COMFYUI_COMMIT=""
MAC_PACK_COMMIT=""
MAC_PACK_NAME="ComfyUI-AppleSilicon-Optimized"  # the folder name engines.toml whitelists

log() { printf '[engines] %s\n' "$*"; }
die() { printf '[engines] error: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || die "macOS only"

marker_get() { sed -n "s/^$1=//p" "$MARKER" 2>/dev/null | tail -n 1 || true; }
marker_set() {
  local tmp
  tmp="$(mktemp "$ENGINES_HOME/.provisioned.XXXXXX")"
  grep -v "^$1=" "$MARKER" > "$tmp" || true
  printf '%s=%s\n' "$1" "$2" >> "$tmp"
  mv "$tmp" "$MARKER"
}

# --- submodules -----------------------------------------------------------
init_submodules() {
  local sub depth
  for sub in "${ENGINE_SUBMODULES[@]}"; do
    if ! [ -f "$ENGINES_SRC/$sub/.git" ] && ! [ -d "$ENGINES_SRC/$sub/.git" ]; then
      log "initialising submodule studio/engines/$sub"
      depth=(); [ "$sub" = omlx ] || depth=(--depth 1)
      git -C "$REPO" submodule update --init ${depth[@]+"${depth[@]}"} "studio/engines/$sub"
    fi
  done
  if [ "$EXTERNAL_OMLX" != 1 ]; then
    OMLX_COMMIT="$(git -C "$ENGINES_SRC/omlx" rev-parse HEAD)"
  fi
  if [ "$BUILD_COMFYUI" != 0 ]; then
    COMFYUI_COMMIT="$(git -C "$ENGINES_SRC/comfyui" rev-parse HEAD)"
    MAC_PACK_COMMIT="$(git -C "$ENGINES_SRC/comfyui-mac-pack" rev-parse HEAD)"
  fi
}

# The engines are built from the submodule checkouts, so those must be exactly what the repo
# pins and untouched: a '+' (checked out elsewhere), '-' (not initialised) or 'U' prefix in
# `git submodule status`, or any local change, would provision a venv from a commit nothing records.
check_submodule_pins() {
  local line sub dirty paths=()
  for sub in "${ENGINE_SUBMODULES[@]}"; do paths+=("studio/engines/$sub"); done
  [ "${#paths[@]}" -gt 0 ] || return 0
  while IFS= read -r line; do
    case "${line:0:1}" in
      " ") ;;
      *) die "submodule pin mismatch: $line (check out the pinned commit, or commit the submodule bump)" ;;
    esac
  done < <(git -C "$REPO" submodule status -- "${paths[@]}")
  for sub in "${ENGINE_SUBMODULES[@]}"; do
    dirty="$(git -C "$ENGINES_SRC/$sub" status --porcelain)"
    [ -z "$dirty" ] || die "submodule studio/engines/$sub has local changes; commit or discard them first"
  done
}

# Export the committed tree (no .git, no untracked files) so builds never dirty the submodule.
export_tree() { # <submodule dir> <dest>
  rm -rf "$2"; mkdir -p "$2"
  git -C "$1" archive HEAD | tar -x -C "$2"
}

# Source patches carried on top of the ComfyUI submodule: studio/engines/comfyui-patches/*.patch,
# applied in sorted (C locale) order to the EXPORTED tree, never to the submodule checkout.
# Paths in a patch are relative to the ComfyUI root (-p1). Drop a patch when upstream has it.
comfyui_patch_files() {
  local dir="$ENGINES_SRC/comfyui-patches"
  [ -d "$dir" ] || return 0
  find "$dir" -maxdepth 1 -type f -name '*.patch' | LC_ALL=C sort
}

# Suffix for the comfyui marker: empty with no patches (existing markers stay valid), else
# ":patches-<12 hex>" over every patch's name and content, so adding, removing or editing a patch restages.
comfyui_patches_key() {
  local files f
  files="$(comfyui_patch_files)"
  [ -n "$files" ] || return 0
  printf ':patches-%s' "$(
    while IFS= read -r f; do printf '%s %s\n' "$(basename "$f")" "$(shasum -a 256 < "$f" | cut -d' ' -f1)"; done <<<"$files" \
      | shasum -a 256 | cut -c1-12
  )"
}

apply_comfyui_patches() { # <exported src dir>
  local dest="$1" files f out
  files="$(comfyui_patch_files)"
  [ -n "$files" ] || return 0
  while IFS= read -r f; do
    log "comfyui: applying $(basename "$f")"
    out="$(patch -p1 -F0 -N -s --no-backup-if-mismatch -d "$dest" -i "$f" 2>&1)" \
      || { printf '%s\n' "$out" >&2; die "comfyui source patch $(basename "$f") does not apply to $COMFYUI_COMMIT (drop it if upstream has it now)"; }
  done <<<"$files"
  if find "$dest" \( -name '*.rej' -o -name '*.orig' \) | grep -q .; then
    die "comfyui source patches left .rej/.orig files in $dest"
  fi
}

# True when a running engine has files open under the given venv. pgrep -f on the
# interpreter path is not enough: oMLX renames itself to "omlx-server" (setproctitle)
# and a venv python resolves to its base interpreter in the process list.
venv_in_use() { # <venv dir>
  local pid
  # ComfyUI runs "<venv>/bin/python <venv>/src/main.py", so its source path identifies it too.
  for pid in $(pgrep -x omlx-server; pgrep -f "$1/bin/python"; pgrep -f "$1/src/main.py"); do
    lsof -p "$pid" -Fn 2>/dev/null | grep "^n$1/" >/dev/null && return 0
  done
  return 1
}
guard_running() { # <venv dir>
  if venv_in_use "$1" && [ "${FORCE_REPLACE_RUNNING:-0}" != "1" ]; then
    die "$1 is in use by a running engine; stop the helper first (Settings, Engines enabled) or set FORCE_REPLACE_RUNNING=1"
  fi
}

# --- python selection -----------------------------------------------------
HAVE_UV=0; command -v uv >/dev/null 2>&1 && HAVE_UV=1

make_venv() { # <dir> <python spec, e.g. 3.13 or 3.11+>
  local dir="$1" spec="$2"
  if [ "$HAVE_UV" = 1 ]; then
    uv venv --quiet --clear --python "$spec" "$dir"
  else
    local py="" cand
    for cand in python3.13 python3.12 python3.11; do
      command -v "$cand" >/dev/null 2>&1 && { py="$cand"; break; }
    done
    [ -n "$py" ] || die "no python 3.11-3.13 found and uv is not installed"
    rm -rf "$dir"
    "$py" -m venv "$dir"
  fi
}

pip_install() { # <venv dir> <pip args...>
  local dir="$1"; shift
  if [ "$HAVE_UV" = 1 ]; then
    uv pip install --quiet --python "$dir/bin/python" "$@"
  else
    "$dir/bin/python" -m pip install --quiet "$@"
  fi
}

# --- staging --------------------------------------------------------------
stage_wrappers() {
  # Staging is generated bundle input. Recreate it so a previous build cannot retain
  # resources for an engine that is no longer bundled.
  rm -rf "$STAGING"
  mkdir -p "$STAGING"
  local f
  for f in omlx-launch comfyui-launch engines_launch.py engines-common.sh; do
    cmp -s "$WRAPPERS/$f" "$STAGING/$f" || install -m 0755 "$WRAPPERS/$f" "$STAGING/$f"
  done
}

# --- venvs ----------------------------------------------------------------
# A staged venv carries .staged: line 1 the .provisioned key, line 2 its value, then any extra
# "key=value" markers to record with it.
staged_ok() { # <new dir> <want>
  [ -x "$1/bin/python" ] && [ -f "$1/.staged" ] && [ "$(sed -n 2p "$1/.staged")" = "$2" ]
}

record_staged() { # <new dir> <key> <value> [extra key=value ...]
  local dir="$1"; shift
  printf '%s\n' "$@" > "$dir/.staged"
}

# The live venv already matches the pin, so a staged <venv>.new is left over from a pin that was
# since reverted: swapping it in would record a commit the repo does not pin.
discard_stale_staged() { # <new dir>
  [ -d "$1" ] || return 0
  log "discarding stale staged venv $1 (the live venv already matches the pin)"
  rm -rf "$1"
}

# Only ever called on a freshly staged venv (stage_omlx). The live venv is never re-validated
# here: an old pin has no omlx_web and would fail the check for the wrong reason.
validate_omlx() { # <venv dir> <kernels 0|1: 1 when the custom kernels were built>
  # omlx_web carries the dashboard; without it the server quietly serves the API only. The other
  # imports load the server, admin routes and expert-streaming integration the helper runs.
  "$1/bin/python" -c "import omlx, omlx_web, mlx.core, mlx_lm, mlx_vlm, omlx.server, omlx.admin.routes, omlx.expert_streaming.integrate; from importlib.resources import files; assert files('omlx_web').joinpath('templates/dashboard.html').is_file(), 'omlx_web templates missing'; print('omlx', omlx.__version__)"
  if [ "${2:-0}" = 1 ]; then
    "$1/bin/python" -c "from omlx.custom_kernels import native_kernel_status as s; bad={k: v['import_error'] for k, v in s().items() if not v['available']}; assert not bad, bad"
  fi
  # Startup smoke test: the entry point the helper execs must load and parse its CLI.
  "$1/bin/python" -m omlx.cli serve --help >/dev/null
}

stage_omlx() {
  local venv="$ENGINES_HOME/omlx" new="$ENGINES_HOME/omlx.new"
  local want="$OMLX_COMMIT:py$OMLX_PYTHON:kernels$OMLX_WITH_CUSTOM_KERNEL:extras[$OMLX_EXTRAS]"
  if [ "$FORCE" = 0 ] && [ "$(marker_get omlx)" = "$want" ] && [ -x "$venv/bin/python" ]; then
    log "omlx venv: up to date ($OMLX_COMMIT)"
    discard_stale_staged "$new"
    return
  fi
  if [ "$FORCE" = 0 ] && staged_ok "$new" "$want"; then
    log "omlx venv: already staged ($OMLX_COMMIT)"
    return
  fi
  log "omlx venv: staging $OMLX_COMMIT in $new (this resolves and builds the pinned MLX stack; it can take several minutes)"
  local src="$BUILD_ROOT/omlx"
  export_tree "$ENGINES_SRC/omlx" "$src"
  local target="$src"; [ -n "$OMLX_EXTRAS" ] && target="${src}[$OMLX_EXTRAS]"
  local kernels="$OMLX_WITH_CUSTOM_KERNEL"
  make_venv "$new" "$OMLX_PYTHON"
  if [ "$kernels" = 1 ]; then
    if ! OMLX_WITH_CUSTOM_KERNEL=1 pip_install "$new" "$target" >"$BUILD_ROOT/omlx-install.log" 2>&1; then
      log "omlx: custom kernel build failed (see $BUILD_ROOT/omlx-install.log); retrying without them"
      kernels=0
      make_venv "$new" "$OMLX_PYTHON"
    fi
  fi
  if [ "$kernels" = 0 ]; then
    pip_install "$new" "$target" >"$BUILD_ROOT/omlx-install.log" 2>&1 \
      || { tail -n 30 "$BUILD_ROOT/omlx-install.log" >&2; die "omlx install failed (log: $BUILD_ROOT/omlx-install.log)"; }
  fi
  validate_omlx "$new" "$kernels"
  # Record the requested key (not the fallback result) so a fallback does not loop forever.
  record_staged "$new" omlx "$want" "omlx_kernels=$kernels"
  rm -rf "$src"
}

# Import check, then the smoke test ComfyUI ships for CI: --quick-test-for-ci initialises every
# node and exits before binding a port. Run from src/ like the helper does, with a scratch data dir.
# With the Mac pack it runs on MPS with only that node allowed, because a failed custom node import
# is just a log line to ComfyUI. First start compiles Metal kernels, which takes about a minute.
validate_comfyui() { # <venv dir>
  "$1/bin/python" -c "import torch, torchvision, safetensors, aiohttp; assert torch.backends.mps.is_available(), 'MPS unavailable'; print('torch', torch.__version__)"
  mkdir -p "$BUILD_ROOT/comfyui-smoke"
  local rc=0
  python3 - "$1" "$BUILD_ROOT/comfyui-smoke" "$MAC_PACK_NAME" <<'PY' || rc=$?
import os, subprocess, sys
venv, smoke, pack = sys.argv[1:4]
cmd = [f"{venv}/bin/python", "main.py", "--quick-test-for-ci", "--base-directory", smoke,
       "--disable-all-custom-nodes"]
has_pack = os.path.isdir(f"{venv}/mac-pack")
if has_pack:
    os.makedirs(f"{smoke}/custom_nodes", exist_ok=True)
    os.symlink(f"{venv}/mac-pack", f"{smoke}/custom_nodes/{pack}")
    cmd += ["--whitelist-custom-nodes", pack]
else:
    cmd.append("--cpu")
try:
    run = subprocess.run(cmd, cwd=f"{venv}/src", timeout=300, capture_output=True, text=True,
                         env={**os.environ, "ASFP8_AUTOFIX": "0"})
except subprocess.TimeoutExpired:
    print("ComfyUI smoke test timed out after 300 s", file=sys.stderr)
    sys.exit(1)
out = run.stdout + run.stderr
if run.returncode != 0:
    print(out[-3000:], file=sys.stderr)
    sys.exit(1)
if has_pack:
    bad = [l for l in out.splitlines()
           if "IMPORT FAILED" in l or "NATIVE METAL KERNELS DISABLED" in l or "is not a checked build" in l
           or ("[AppleSilicon-Optimized] patch " in l and " failed: " in l)]
    if bad or "[AppleSilicon-Optimized] ASFP8_NATIVE=1" not in out:
        print("the Mac pack did not load cleanly:\n" + "\n".join(bad or [out[-3000:]]), file=sys.stderr)
        sys.exit(1)
PY
  # the scratch data dir (db, temp, user) is only for this check
  rm -rf "$BUILD_ROOT/comfyui-smoke"
  return "$rc"
}

# The Mac pack checks its PyTorch build and dependencies at start and would install what is missing.
# They are pinned in comfyui-constraints.txt, so --check must pass here; the second call only records that.
install_mac_pack() { # <venv dir>
  export_tree "$ENGINES_SRC/comfyui-mac-pack" "$1/mac-pack"
  pip_install "$1" -r "$1/mac-pack/requirements.txt" -c "$ENGINES_SRC/comfyui-constraints.txt" \
    >"$BUILD_ROOT/comfyui-mac-pack-install.log" 2>&1 \
    || { tail -n 30 "$BUILD_ROOT/comfyui-mac-pack-install.log" >&2; die "Mac pack dependencies failed to install"; }
  "$1/bin/python" "$1/mac-pack/install.py" --check \
    || die "the Mac pack does not accept the pinned PyTorch build; check comfyui-constraints.txt against its dev/tested_runtime.json"
  "$1/bin/python" "$1/mac-pack/install.py"
}

# ComfyUI loads custom nodes from its data dir. The link goes through the live path, so a swap or a
# rollback switches the pack with the venv.
link_mac_pack() {
  local target="$ENGINES_HOME/comfyui/mac-pack" link
  link="$(comfyui_data_dir)/custom_nodes/$MAC_PACK_NAME"
  if [ -L "$link" ] && [ "$(readlink "$link")" = "$target" ]; then return 0; fi
  if [ -e "$link" ] || [ -L "$link" ]; then
    die "$link is a separate copy of the Mac pack; move it away first"
  fi
  mkdir -p "$(dirname "$link")"
  ln -s "$target" "$link"
}

# [comfyui] data_dir from engines.toml, expanded as engines_launch.py does, or the launcher's default.
comfyui_data_dir() {
  python3 - "$WRAPPERS" "$ENGINES_HOME" <<'PY'
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import engines_launch
home = Path(sys.argv[2])
data_dir = None
if (home / "engines.toml").exists():
    data_dir = engines_launch.tomllib.loads((home / "engines.toml").read_text()).get("comfyui", {}).get("data_dir")
print(engines_launch.expand(data_dir) if data_dir else home / "comfyui-data")
PY
}

# The swap unit is the whole <ENGINES_HOME>/comfyui dir: the venv AND src/ (an exported copy of the
# submodule tree), so swap, rollback and the in-use check move both together.
stage_comfyui() {
  local venv="$ENGINES_HOME/comfyui" new="$ENGINES_HOME/comfyui.new"
  local constraints="$ENGINES_SRC/comfyui-constraints.txt"
  local want="$COMFYUI_COMMIT:py$COMFYUI_PYTHON:constraints-$(shasum -a 256 "$constraints" | cut -c1-12)$(comfyui_patches_key)${MAC_PACK_COMMIT:+:macpack-${MAC_PACK_COMMIT:0:12}}"
  if [ "$FORCE" = 0 ] && [ "$(marker_get comfyui)" = "$want" ] && [ -x "$venv/bin/python" ]; then
    log "comfyui venv: up to date ($COMFYUI_COMMIT)"
    discard_stale_staged "$new"
    return
  fi
  if [ "$FORCE" = 0 ] && staged_ok "$new" "$want"; then
    log "comfyui venv: already staged ($COMFYUI_COMMIT)"
    return
  fi
  log "comfyui venv: staging $COMFYUI_COMMIT in $new (this installs torch and the pinned stack, about 1.5 GB; it can take several minutes)"
  make_venv "$new" "$COMFYUI_PYTHON"
  export_tree "$ENGINES_SRC/comfyui" "$new/src"
  apply_comfyui_patches "$new/src"
  pip_install "$new" -r "$new/src/requirements.txt" -c "$constraints" >"$BUILD_ROOT/comfyui-install.log" 2>&1 \
    || { tail -n 30 "$BUILD_ROOT/comfyui-install.log" >&2; die "comfyui install failed (log: $BUILD_ROOT/comfyui-install.log)"; }
  if [ -n "$MAC_PACK_COMMIT" ]; then
    install_mac_pack "$new"
    link_mac_pack
  fi
  validate_comfyui "$new"
  record_staged "$new" comfyui "$want"
}

# Venv scripts (entry points, activate) embed the path the venv was built at; after the move
# from <venv>.new to <venv> they must point at the live path. `python -m` needs no fix.
fix_venv_paths() { # <live dir> <built-at dir>
  local file tmp
  while IFS= read -r file; do
    tmp="$(mktemp "$ENGINES_HOME/.fixpath.XXXXXX")"
    sed "s|$2|$1|g" "$file" >"$tmp" && cat "$tmp" >"$file"
    rm -f "$tmp"
  done < <(LC_ALL=C grep -rIl -- "$2" "$1/bin" "$1/pyvenv.cfg" 2>/dev/null || true)
}

# True when the venv can be replaced right now.
swap_allowed() { # <live dir>
  [ ! -x "$1/bin/python" ] && return 0
  ! venv_in_use "$1" || [ "${FORCE_REPLACE_RUNNING:-0}" = "1" ]
}

# Swap a staged venv in: live -> .old, .new -> live, then record the markers. Only while no
# engine runs from the live venv; otherwise the staged venv stays in .new.
swap_venv() { # <live dir>
  local venv="$1" new="$1.new" old="$1.old" key want line extra
  [ -d "$new" ] || return 0
  key="$(sed -n 1p "$new/.staged" 2>/dev/null || true)"
  want="$(sed -n 2p "$new/.staged" 2>/dev/null || true)"
  [ -n "$key" ] && [ -n "$want" ] || die "$new has no valid .staged record (an interrupted build?); delete it and re-run"
  if ! swap_allowed "$venv"; then
    log "$(basename "$venv"): staged in $new but an engine is running from $venv; not swapping."
    log "  stop the helper and run studio/scripts/update-engines-mac.sh (or re-run with --swap-only once it is stopped)"
    PENDING_SWAPS=$((PENDING_SWAPS + 1))
    return 0
  fi
  log "$(basename "$venv"): swapping the staged venv in (previous kept as $(basename "$old"))"
  rm -rf "$old" "$venv.failed"
  if [ -d "$venv" ]; then
    mv "$venv" "$old"
    {
      printf '%s=%s\n' "$key" "$(marker_get "$key")"
      tail -n +3 "$new/.staged" | while IFS= read -r line; do
        extra="${line%%=*}"; printf '%s=%s\n' "$extra" "$(marker_get "$extra")"
      done
    } >"$old/.prev-markers"
  fi
  if ! mv "$new" "$venv"; then
    [ ! -d "$old" ] || mv "$old" "$venv"
    die "could not move $new into place; the previous venv was put back"
  fi
  fix_venv_paths "$venv" "$new"
  marker_set "$key" "$want"
  tail -n +3 "$venv/.staged" | while IFS= read -r line; do marker_set "${line%%=*}" "${line#*=}"; done
  rm -f "$venv/.staged"
}

# Put <venv>.old back as the live venv (the failed one is kept as <venv>.failed) and restore the
# markers it was swapped in with. Only while no engine runs from the live venv.
rollback_venv() { # <live dir>
  local venv="$1" old="$1.old" line
  if [ ! -d "$old" ]; then
    log "$(basename "$venv"): no $(basename "$old") to roll back to"
    return 0
  fi
  swap_allowed "$venv" || die "$venv is in use by a running engine; stop the helper first"
  log "$(basename "$venv"): rolling back to $(basename "$old")"
  rm -rf "$venv.failed"
  [ ! -d "$venv" ] || mv "$venv" "$venv.failed"
  mv "$old" "$venv"
  if [ -f "$venv/.prev-markers" ]; then
    while IFS= read -r line; do marker_set "${line%%=*}" "${line#*=}"; done <"$venv/.prev-markers"
    rm -f "$venv/.prev-markers"
  fi
}

# Brings an engines.toml written by an older release up to date without touching other settings.
# The retired peer URL is removed only when it has the old generated value.
# Nothing is written when there is nothing to change, so a second run is a no-op; otherwise the
# original is copied to engines.toml.bak-<timestamp> first. The result must still parse (tomllib).
migrate_config() {
  local cfg="$ENGINES_HOME/engines.toml"
  if [ ! -e "$cfg" ]; then
    log "engines.toml: not present, nothing to migrate"
    return 0
  fi
  python3 - "$cfg" "$(date +%Y%m%d-%H%M%S)" "$WRAPPERS/engines.default.toml" <<'PY'
import os
import re
import shutil
import sys

cfg, ts, default_cfg = sys.argv[1:4]
try:
    import tomllib
except ImportError:  # python < 3.11: skip the validation, the edit is still conservative
    tomllib = None


def say(msg):
    print(f"[engines] engines.toml: {msg}", flush=True)


def parses(text):
    if tomllib is None:
        return True
    try:
        tomllib.loads(text)
        return True
    except tomllib.TOMLDecodeError:
        return False


with open(cfg, newline="") as fh:
    text = fh.read()
if not parses(text):
    say("is not valid TOML; migration skipped, file left untouched")
    sys.exit(0)

lines = text.splitlines(keepends=True)
eol = "\r\n" if "\r\n" in text else "\n"
HEADER = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")


def span(name):
    """(header index, end index exclusive) of a [section], or None."""
    start = None
    for i, line in enumerate(lines):
        m = HEADER.match(line.rstrip("\r\n"))
        if not m:
            continue
        if start is not None:
            return start, i
        if re.sub(r"\s+", "", m.group(1)) == name:
            start = i
    return (start, len(lines)) if start is not None else None


changes = []
PEER = 'OMLX_PEER_EVICT_URLS = "http://127.0.0.1:8001"'
env = span("omlx.env")
if env:
    peer_lines = [i for i in range(env[0] + 1, env[1]) if lines[i].strip() == PEER]
    if peer_lines:
        # The comment the old migration wrote right above the line goes with it.
        drop = set(peer_lines)
        drop.update(i - 1 for i in peer_lines if i - 1 > env[0] and lines[i - 1].startswith("# oMLX asks the ds4 launcher"))
        for i in sorted(drop, reverse=True):
            del lines[i]
        changes.append(f"[omlx.env] removed {PEER}")

    # Debug switches oMLX 0.7.1 no longer reads. Only the exact generated lines go; another value or a
    # comment means the user touched them, so they stay.
    RETIRED = [
        'OMLX_QWEN35_SPARSE_BOUNDARIES = "1"',
        'OMLX_NAX = "1"',
        'OMLX_QWEN35_QMM_NAX_VARIANT = "0"',
    ]
    env = span("omlx.env")
    retired_lines = [i for i in range(env[0] + 1, env[1]) if lines[i].strip() in RETIRED]
    if retired_lines:
        names = [lines[i].strip().split(" = ")[0] for i in retired_lines]
        for i in sorted(retired_lines, reverse=True):
            del lines[i]
        changes.append("[omlx.env] removed retired debug switches: " + ", ".join(names))

# A config written before ComfyUI existed gets the default [comfyui] section appended; an existing
# [comfyui] (or [comfyui.*]) is the user's and is never touched.
COMFYUI_MARK = "# ComfyUI (bundled helper"


def has_comfyui():
    for line in lines:
        m = HEADER.match(line.rstrip("\r\n"))
        if m and re.sub(r"\s+", "", m.group(1)).split(".")[0] == "comfyui":
            return True
    return False


OLD_COMFY_ARGS = '["--lowvram", "--disable-smart-memory", "--cpu-vae", "--disable-all-custom-nodes", "--offline"]'
CACHE_COMFY_ARGS = '["--lowvram", "--disable-smart-memory", "--cpu-vae", "--disable-all-custom-nodes", "--offline", "--cache-none"]'
NEW_COMFY_ARGS = '["--lowvram", "--disable-smart-memory", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "ComfyUI-AppleSilicon-Optimized", "--offline", "--cache-none"]'
WATERMARKS = [
    ("PYTORCH_MPS_LOW_WATERMARK_RATIO", '"0.5"'),
    ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", '"0.8"'),
]
WATERMARK_NOTE = [
    "# Reclaim freed MPS buffers early and cap MPS memory so Qwen-Image edit jobs do not grow to 80 GB",
    "# (added by the engines.toml migration; see comfyui-edit-memory-diag.md).",
]
MAC_PACK_ENV = [
    ("ASFP8_DISABLE", '"attn_router_mps,attention_backend,flash_attn_mtl"'),
    ("ASFP8_AUTOFIX", '"0"'),
]
MAC_PACK_NOTE = [
    "# Mac pack: keep ComfyUI's own attention (same pictures per seed) and never install packages at start.",
]

if has_comfyui():
    # extra_args is replaced only when it is exactly the old generated default; a customized line stays.
    sec = span("comfyui")
    generated_args = False
    if sec:
        for i in range(sec[0] + 1, sec[1]):
            m = re.match(r"^(\s*extra_args\s*=\s*)(.*?)(\r?\n?)$", lines[i])
            if m and m.group(2) in (OLD_COMFY_ARGS, CACHE_COMFY_ARGS):
                if m.group(2) == OLD_COMFY_ARGS:
                    changes.append("[comfyui] extra_args gained --cache-none")
                lines[i] = m.group(1) + NEW_COMFY_ARGS + m.group(3)
                changes.append("[comfyui] extra_args loads the Mac pack and decodes on the GPU")
            if m and m.group(2) in (OLD_COMFY_ARGS, CACHE_COMFY_ARGS, NEW_COMFY_ARGS):
                generated_args = True
                break
    # Watermark keys are added to an existing [comfyui.env] section, or a new one, never overwritten.
    env_sec = span("comfyui.env")
    present = set()
    if env_sec:
        for i in range(env_sec[0] + 1, env_sec[1]):
            m = re.match(r"^\s*([A-Za-z0-9_]+)\s*=", lines[i])
            if m:
                present.add(m.group(1))
    missing = [(k, v) for k, v in WATERMARKS if k not in present]
    pack_missing = [(k, v) for k, v in MAC_PACK_ENV if k not in present] if generated_args else []
    if missing or pack_missing:
        trial = list(lines)
        add = []
        for note, keys in ((WATERMARK_NOTE, missing), (MAC_PACK_NOTE, pack_missing)):
            if keys:
                add += [n + eol for n in note] + [f"{k} = {v}{eol}" for k, v in keys]
        if env_sec:
            at = env_sec[0] + 1
            for i in range(env_sec[0] + 1, env_sec[1]):
                s_ = trial[i].strip()
                if s_ and not s_.startswith("#"):
                    at = i + 1
            if not trial[at - 1].endswith(("\n", "\r")):
                trial[at - 1] += eol
            trial[at:at] = add
        else:
            if trial and not trial[-1].endswith(("\n", "\r")):
                trial[-1] += eol
            if trial and trial[-1].strip():
                trial.append(eol)
            trial.append(f"[comfyui.env]{eol}")
            trial.extend(add)
        if parses("".join(trial)):
            lines[:] = trial
            changes.append("[comfyui.env] added " + ", ".join(k for k, _ in missing + pack_missing))
        else:
            say("could not add the ComfyUI env keys (env is defined another way); left as is")

if not has_comfyui():
    try:
        with open(default_cfg, newline="") as fh:
            default_lines = fh.read().splitlines(keepends=True)
        block = default_lines[next(i for i, l in enumerate(default_lines) if l.startswith(COMFYUI_MARK)):]
    except (OSError, StopIteration):
        block = []
        say("the default [comfyui] section was not found; not appended")
    if block:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += eol
        if lines and lines[-1].strip():
            lines.append(eol)
        lines.extend(l.rstrip("\r\n") + eol for l in block)
        changes.append("appended [comfyui] section")

if not changes:
    say("up to date, nothing to migrate")
    sys.exit(0)

new_text = "".join(lines)
if not parses(new_text):
    say("the migrated file would not parse; left untouched")
    sys.exit(1)

backup = f"{cfg}.bak-{ts}"
n = 0
while os.path.exists(backup):
    n += 1
    backup = f"{cfg}.bak-{ts}-{n}"
shutil.copy2(cfg, backup)
say(f"backup written: {backup}")
tmp = f"{cfg}.migrate.tmp"
with open(tmp, "w", newline="") as fh:
    fh.write(new_text)
shutil.copymode(cfg, tmp)
os.replace(tmp, cfg)
for change in changes:
    say(f"migrated {change}")
say("takes effect when the helpers next restart")
PY
}

write_default_config() {
  local cfg="$ENGINES_HOME/engines.toml"
  if [ -e "$cfg" ]; then
    log "engines.toml: present, keeping your settings"
    migrate_config
  else
    install -m 0644 "$WRAPPERS/engines.default.toml" "$cfg"
    log "engines.toml: wrote defaults to $cfg"
  fi
}

PENDING_SWAPS=0

main() {
  mkdir -p "$ENGINES_HOME" "$BUILD_ROOT"
  touch "$MARKER"
  case "$MODE" in
    swap)
      [ "$EXTERNAL_OMLX" = 1 ] || swap_venv "$ENGINES_HOME/omlx"
      if [ "$BUILD_COMFYUI" != 0 ]; then swap_venv "$ENGINES_HOME/comfyui"; fi
      [ "$PENDING_SWAPS" = 0 ] || die "$PENDING_SWAPS staged venv(s) not swapped (an engine is running)"
      log "swap done"
      return 0 ;;
    migrate)
      migrate_config
      return 0 ;;
    rollback)
      local name
      [ "${#ROLLBACK_NAMES[@]}" -gt 0 ] || ROLLBACK_NAMES=(omlx comfyui)
      for name in "${ROLLBACK_NAMES[@]}"; do rollback_venv "$ENGINES_HOME/$name"; done
      log "rollback done"
      return 0 ;;
  esac
  init_submodules
  check_submodule_pins
  stage_wrappers
  if [ "$SKIP_VENVS" = 0 ]; then
    [ "$EXTERNAL_OMLX" = 1 ] || stage_omlx
    if [ "$BUILD_COMFYUI" != 0 ]; then
      stage_comfyui
    else
      log "comfyui: skipped (UNSLOTH_BUILD_COMFYUI=0)"
    fi
    if [ "$MODE" = full ]; then
      [ "$EXTERNAL_OMLX" = 1 ] || swap_venv "$ENGINES_HOME/omlx"
      if [ "$BUILD_COMFYUI" != 0 ]; then swap_venv "$ENGINES_HOME/comfyui"; fi
    fi
  fi
  write_default_config
  log "done (omlx=${OMLX_COMMIT:0:8} comfyui=${COMFYUI_COMMIT:0:8}); staging: $STAGING"
  [ "$PENDING_SWAPS" = 0 ] || log "$PENDING_SWAPS staged venv(s) are waiting in $ENGINES_HOME/*.new"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
