#!/usr/bin/env bash
# Set up this repo on the RTX 4080 machine, inside WSL2 Ubuntu. Run from anywhere in the clone:
#     bash scripts/setup_wsl_gpu.sh
# Needs first (once, with sudo):  sudo apt update && sudo apt install -y python3-venv python3-pip git
# Stops at the first problem. Re-running it is safe (reuses .venv).
set -euo pipefail
cd "$(dirname "$0")/.."

case "$PWD" in
  /mnt/*) echo "STOP: the clone is on the Windows drive ($PWD). Clone into the Linux home (cd ~ && git clone ...);"
          echo "      /mnt/c is many times slower from WSL and breaks file watching."; exit 1 ;;
esac
grep -qi microsoft /proc/version || echo "note: this does not look like WSL; fine on plain Linux with an NVIDIA driver."

command -v nvidia-smi >/dev/null || { echo "STOP: nvidia-smi not found. Update the NVIDIA driver on the Windows side,"
                                      echo "      then 'wsl --shutdown' and reopen Ubuntu. Never install a driver inside WSL."; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

python3 -c 'import sys; assert sys.version_info[:2] >= (3, 12), sys.version' \
  || { echo "STOP: need Python 3.12+ (Ubuntu 24.04 ships it): wsl --install -d Ubuntu-24.04"; exit 1; }
[ -d .venv ] || python3 -m venv .venv || { echo "STOP: sudo apt install -y python3-venv"; exit 1; }
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install -q -U pip
python -m pip install -q -r requirements-gpu.txt

python -m tensorfab.device
python - <<'PY'
import sys, jax
b = jax.default_backend()
print(f"JAX {jax.__version__} backend={b} devices={jax.devices()}")
if b != "gpu":
    sys.exit("STOP: JAX is on the CPU. The CUDA wheel did not take: check `nvidia-smi` and the pip output above.")
PY

echo
echo "Clock: $(date '+%Y-%m-%d %H:%M %Z')  (run ids are local timestamps; set the same time zone as the Mac:"
echo "       sudo timedatectl set-timezone <Region/City>)"
echo "Setup OK. Next, from HANDOFF.md 'PC first run': the gates, then the benchmarks, one at a time."
