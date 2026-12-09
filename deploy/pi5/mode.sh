#!/usr/bin/env bash
# Switch the Pi 5 between the edge-ai stack and OneVoice without either breaking the other.
#
#   deploy/pi5/mode.sh status     who holds the NPU, which edge-ai services/ports are up
#   deploy/pi5/mode.sh onevoice   stop the edge-ai stack (its own stop-stack.sh), then
#                                 check the box is quiet enough to benchmark
#   deploy/pi5/mode.sh edge-ai    refuse while an OneVoice job runs, else start the
#                                 edge-ai stack with its own start-stack.sh
#   deploy/pi5/mode.sh check      exit 1 unless OneVoice may run now (use before a bench)
#
# What is shared and why this is enough:
# - The Hailo-10H (/dev/h1x-0) is opened by one process at a time; both projects use it.
# - Latency benchmarks need all 4 cores; the edge-ai stack (llama-server :8080,
#   whisper :8085, bridge :8090, vision) would make OneVoice numbers meaningless.
# - Nothing else is shared: separate venvs (OneVoice .venv / ~/.venvs/*, edge-ai venv-pi5,
#   /mnt/usb/hailo/venv55), no ports opened by OneVoice, no systemd units, and OneVoice
#   never installs or upgrades the apt HailoRT 5.5.0 driver/library. Keep it that way.
set -uo pipefail

EDGE=${EDGE_AI_DIR:-/mnt/usb/edge-ai}
NPU=/dev/h1x-0
PORTS=(8080 8085 8090 5902)
EDGE_UNITS=(llama-server copilot-whisper copilot-bridge copilot-native-capture)
ONEVOICE_PAT='scripts.bench_device|hailo-encoder|build_job.py|pad_probe.py'

npu_holders() {
  local p
  for p in /proc/[0-9]*; do
    if ls -l "$p/fd" 2>/dev/null | grep -q "$NPU"; then
      echo "${p#/proc/} $(tr '\0' ' ' <"$p/cmdline" | cut -c1-80)"
    fi
  done
}

edge_up() {
  local u port
  for u in "${EDGE_UNITS[@]}"; do
    systemctl --user is-active --quiet "$u" 2>/dev/null && echo "unit $u"
  done
  systemctl is-active --quiet edgeflow-vision 2>/dev/null && echo "unit edgeflow-vision"
  for port in "${PORTS[@]}"; do
    ss -ltn "sport = :$port" 2>/dev/null | grep -q LISTEN && echo "port :$port"
  done
}

onevoice_up() { pgrep -af "$ONEVOICE_PAT" | grep -v -e pgrep -e mode.sh; }

status() {
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "throttled: $(vcgencmd get_throttled 2>/dev/null)  $(vcgencmd measure_temp 2>/dev/null)"
  echo "hailort: $(dpkg-query -W -f='${Version}' hailort 2>/dev/null)  driver $(cat /sys/module/hailo1x_pci/version 2>/dev/null)"
  echo "NPU holders:"; npu_holders | sed 's/^/  /'
  echo "edge-ai up:"; edge_up | sed 's/^/  /'
  echo "onevoice jobs:"; onevoice_up | sed 's/^/  /'
}

check() {
  local bad=0
  if [[ -n "$(edge_up)" ]]; then echo "edge-ai stack is up:"; edge_up; bad=1; fi
  if [[ -n "$(npu_holders)" ]]; then echo "NPU busy:"; npu_holders; bad=1; fi
  if [[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" != performance ]]; then
    echo "governor is not 'performance' (needs: sudo cpupower frequency-set -g performance)"
    bad=1
  fi
  ((bad)) && { echo "-> not ready for OneVoice (run: $0 onevoice)"; return 1; }
  echo "ready for OneVoice"
}

case "${1:-status}" in
  status) status ;;
  check) check ;;
  onevoice)
    [[ -x "$EDGE/deploy-pi5/stop-stack.sh" ]] && bash "$EDGE/deploy-pi5/stop-stack.sh"
    systemctl --user stop copilot-native-capture 2>/dev/null || true
    sleep 2
    check
    ;;
  edge-ai)
    if [[ -n "$(onevoice_up)" ]]; then
      echo "OneVoice job running; let it finish (or stop it) first:"; onevoice_up; exit 1
    fi
    bash "$EDGE/deploy-pi5/start-stack.sh"
    ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
