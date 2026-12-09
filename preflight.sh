#!/usr/bin/env bash
# Preflight check for the Physical AI course project (Isaac Sim 5.1 + Isaac Lab).
#
# Usage (run from the repository root):
#   bash preflight.sh            # system checks only; safe to run before installing anything
#   bash preflight.sh --isaac    # also start Isaac Sim with camera rendering (after `make install-sim`)
#
# The script changes nothing on the machine. It only reads and reports.

set -u
RUN_ISAAC=0
[ "${1:-}" = "--isaac" ] && RUN_ISAAC=1

PASS=0; WARN=0; FAIL=0
pass()    { echo "  [PASS] $*"; PASS=$((PASS+1)); }
warn()    { echo "  [WARN] $*"; WARN=$((WARN+1)); }
fail()    { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
info()    { echo "         $*"; }
section() { echo; echo "== $* =="; }
ver_ge()  { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # true if $1 >= $2

VK_WORKAROUND=0
NV_ICD=""

# ---------------------------------------------------------------- System
section "System"
arch=$(uname -m)
[ "$arch" = "x86_64" ] && pass "Architecture: $arch" || fail "Architecture: $arch (need x86_64)"

if [ -r /etc/os-release ]; then . /etc/os-release; fi
os_desc="${NAME:-unknown} ${VERSION_ID:-?}"
if [ "${ID:-}" = "ubuntu" ] && ver_ge "${VERSION_ID:-0}" "22.04"; then
  pass "OS: $os_desc"
else
  warn "OS: $os_desc (the course tests Ubuntu 22.04 or newer)"
fi

glibc=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$')
if [ -n "$glibc" ] && ver_ge "$glibc" "2.35"; then pass "glibc: $glibc"; else fail "glibc: ${glibc:-unknown} (need 2.35 or newer)"; fi

# ---------------------------------------------------------------- GPU
section "GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi not found: no NVIDIA driver on this machine"
else
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | xargs)
  ver_ge "$drv" "570" && pass "Driver: $drv" || fail "Driver: $drv (need 570 or newer)"

  usable=0; count=0
  while IFS=, read -r idx name total used; do
    idx=$(echo "$idx" | xargs); name=$(echo "$name" | xargs)
    total=$(echo "$total" | tr -dc 0-9); used=$(echo "$used" | tr -dc 0-9)
    free=$((total - used)); count=$((count + 1))
    case "$name" in
      *A100*|*H100*|*H200*|*V100*|*B100*|*B200*) rt="no" ;;
      *RTX*|*L40*|*L4*|*A40*|*A10*)              rt="yes" ;;
      *)                                          rt="unknown" ;;
    esac
    line="GPU $idx: $name, ${free} MiB free of ${total} MiB, RT cores: $rt"
    if [ "$rt" = "no" ]; then
      warn "$line -> training only (no RT cores for camera rendering)"
    elif [ "$free" -lt 16384 ]; then
      warn "$line -> less than 16 GB free right now (in use by other processes?)"
    else
      pass "$line"; usable=$((usable + 1))
    fi
  done < <(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits)

  [ "$usable" -eq 0 ] && fail "No GPU with RT cores and 16 GB free right now: data collection and rollout cannot run"
  if [ "$count" -gt 1 ]; then
    warn "$count GPUs: Isaac Lab enables multi-GPU rendering by default; pass --device cuda:N to pick one"
  fi
  procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  [ "$procs" -gt 0 ] && info "$procs other GPU process(es) running now; memory may be shared"
fi

# ---------------------------------------------------------------- Disk
section "Disk (current directory)"
avail=$(df -BG --output=avail "$PWD" | tail -1 | tr -dc 0-9)
pct=$(df --output=pcent "$PWD" | tail -1 | tr -dc 0-9)
if   [ "$avail" -ge 100 ]; then pass "${avail} GB free"
elif [ "$avail" -ge 40 ];  then warn "${avail} GB free (40 GB for the simulator, plus datasets and checkpoints)"
else                            fail "${avail} GB free (need at least 40 GB)"; fi
[ "$pct" -ge 95 ] && warn "Disk is ${pct}% full; other users may fill it up"

# ---------------------------------------------------------------- Tools
section "Tools"
for t in git make cmake gcc g++ ffmpeg uv; do
  if command -v "$t" >/dev/null 2>&1; then
    v=$("$t" --version 2>&1 | head -1 | cut -c1-60)
    [ "$t" = "ffmpeg" ] && v=$(ffmpeg -version 2>&1 | head -1 | cut -c1-60)
    pass "$t: $v"
  else
    case "$t" in
      uv)            fail "uv missing -> curl -LsSf https://astral.sh/uv/install.sh | sh" ;;
      cmake|gcc|g++) fail "$t missing -> sudo apt-get install -y cmake build-essential" ;;
      ffmpeg)        fail "ffmpeg missing -> sudo apt-get install -y ffmpeg" ;;
      *)             fail "$t missing" ;;
    esac
  fi
done

# ---------------------------------------------------------------- Graphics libraries
section "Graphics libraries (checked by install_sim_host.sh)"
if ls /usr/share/glvnd/egl_vendor.d/*nvidia*.json >/dev/null 2>&1; then
  pass "EGL vendor file for NVIDIA present"
else
  fail "Missing /usr/share/glvnd/egl_vendor.d/10_nvidia.json"
  info "Fix: sudo mkdir -p /usr/share/glvnd/egl_vendor.d && echo '{\"file_format_version\":\"1.0.0\",\"ICD\":{\"library_path\":\"libEGL_nvidia.so.0\"}}' | sudo tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json"
fi
ldconfig -p | grep -q "libEGL_nvidia.so.0 (libc6,x86-64)" && pass "libEGL_nvidia.so.0 found" || fail "libEGL_nvidia.so.0 not found (driver installed without graphics components?)"

if [ -e /usr/lib/x86_64-linux-gnu/libcuda.so ]; then
  pass "libcuda.so symlink present"
else
  fail "Missing /usr/lib/x86_64-linux-gnu/libcuda.so (PhysX would run on CPU and hang)"
  info "Fix: sudo ln -s libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so && sudo ldconfig"
fi

for d in /usr/share/vulkan/icd.d /etc/vulkan/icd.d; do
  [ -f "$d/nvidia_icd.json" ] && NV_ICD="$d/nvidia_icd.json" && break
done
if [ -n "$NV_ICD" ]; then
  pass "Vulkan ICD for NVIDIA: $NV_ICD"
  others=$(ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>/dev/null | grep -E '\.json$' | grep -v nvidia | tr '\n' ' ')
  [ -n "$others" ] && info "Other Vulkan drivers also installed: $others"
else
  fail "No nvidia_icd.json in /usr/share/vulkan/icd.d or /etc/vulkan/icd.d"
fi

# ---------------------------------------------------------------- Vulkan runtime
section "Vulkan runtime (headless)"
vk_ok() { grep -q "driverName *= *NVIDIA" "$1"; }
if ! command -v vulkaninfo >/dev/null 2>&1; then
  warn "vulkaninfo not installed, Vulkan not tested -> sudo apt-get install -y vulkan-tools"
else
  env -u DISPLAY timeout 60 vulkaninfo --summary > /tmp/preflight_vk_plain.txt 2>&1; rc=$?
  if [ "$rc" -eq 0 ] && vk_ok /tmp/preflight_vk_plain.txt; then
    n=$(grep -c "driverName *= *NVIDIA" /tmp/preflight_vk_plain.txt)
    pass "Vulkan lists $n NVIDIA GPU(s) with default settings"
  else
    info "Default Vulkan failed (exit code $rc); retrying with the NVIDIA-only workaround"
    env -u DISPLAY NODEVICE_SELECT=1 VK_DRIVER_FILES="$NV_ICD" VK_ICD_FILENAMES="$NV_ICD" \
      timeout 60 vulkaninfo --summary > /tmp/preflight_vk_fix.txt 2>&1; rc2=$?
    if [ "$rc2" -eq 0 ] && vk_ok /tmp/preflight_vk_fix.txt; then
      VK_WORKAROUND=1
      warn "Vulkan works only with the workaround: export NODEVICE_SELECT=1 VK_DRIVER_FILES=$NV_ICD VK_ICD_FILENAMES=$NV_ICD"
    else
      fail "Vulkan cannot list the NVIDIA GPU even with the workaround (exit code $rc2): ask the server admin"
    fi
  fi
fi

# ---------------------------------------------------------------- Shell session
section "Shell session"
[ -n "${CONDA_DEFAULT_ENV:-}" ] && warn "Conda env '$CONDA_DEFAULT_ENV' is active -> conda deactivate before make install-*/launch-*" || pass "No conda env active"
[ -n "${DISPLAY:-}" ] && warn "DISPLAY=$DISPLAY (SSH X11 forwarding?) -> unset DISPLAY before running the simulator headless" || pass "DISPLAY not set"
[ -n "${HF_USER:-}" ] && pass "HF_USER=$HF_USER" || warn "HF_USER not set"

# ---------------------------------------------------------------- Isaac Sim launch test
if [ "$RUN_ISAAC" -eq 1 ]; then
  section "Isaac Sim launch test (headless, cameras on)"
  if [ ! -f scripts/sim_env.sh ] || [ ! -d .venv-sim ]; then
    fail "Run from the repository root after make install-sim (scripts/sim_env.sh or .venv-sim not found)"
  else
    dev=0
    if command -v nvidia-smi >/dev/null 2>&1; then
      dev=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
            | awk -F, '{print $3-$2, $1}' | sort -n | head -1 | awk '{print $2}' | xargs)
    fi
    cat > /tmp/preflight_isaac.py << 'EOF'
import sys
from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True, enable_cameras=True, device=sys.argv[1])
print("PREFLIGHT_ISAAC_OK", flush=True)
launcher.app.close()
EOF
    info "Using GPU $dev (most free memory). The first start compiles shaders and can take 10+ minutes."
    extra=""
    [ "$VK_WORKAROUND" -eq 1 ] && extra="export NODEVICE_SELECT=1 VK_DRIVER_FILES=$NV_ICD VK_ICD_FILENAMES=$NV_ICD;"
    env -u DISPLAY timeout 1800 bash -c "source scripts/sim_env.sh >/dev/null 2>&1; $extra python /tmp/preflight_isaac.py cuda:$dev" \
      > /tmp/preflight_isaac.log 2>&1; rc=$?
    if grep -q "PREFLIGHT_ISAAC_OK" /tmp/preflight_isaac.log; then
      pass "Isaac Sim started with RTX rendering on cuda:$dev"
    else
      fail "Isaac Sim did not start (exit code $rc; 139 = segmentation fault, 124 = timeout). Log: /tmp/preflight_isaac.log"
      grep -E "\] +0(0[0-9]|1[0-5]): " /tmp/preflight_isaac.log | cut -c1-160 | sed 's/^/         /' | head -16
    fi
  fi
fi

# ---------------------------------------------------------------- Summary
section "Summary"
echo "  PASS: $PASS   WARN: $WARN   FAIL: $FAIL"
if [ "$FAIL" -eq 0 ]; then
  echo "  No blocking problem found."
else
  echo "  Fix every FAIL before installing or running the simulator."
fi
[ "$RUN_ISAAC" -eq 0 ] && echo "  After make install-sim, run: bash preflight.sh --isaac"
exit 0
