#!/bin/bash
# Optional Pi firmware access. Keep the desktop user outside the device group.
set -euo pipefail
cd "$(dirname "$0")"
[[ $EUID != 0 && -x target/release/sia-perf && -c /dev/vcio ]] || { echo "Build sia-perf with Cargo first, then run this as your normal Pi user."; exit 1; }
grep -aq 'Raspberry Pi' /proc/device-tree/model || exit 1
if ! command -v setfacl >/dev/null || ! command -v setcap >/dev/null; then
    sudo apt-get install -y acl libcap2-bin
fi
uid=$(id -u)
dest=/usr/local/libexec/sia-perf
rule=/etc/udev/rules.d/99-sia-vcio.rules
if ! getent group sia-vcio >/dev/null; then sudo groupadd --system sia-vcio; fi
if [[ -n $(getent group sia-vcio | cut -d: -f4) ]]; then
    echo "Expected an empty sia-vcio group, stopping." >&2; exit 1
fi
sudo mkdir -p /usr/local/libexec
if sudo test -e "$dest" && ! sudo test -e "$dest.pre-050"; then
    sudo cp -a "$dest" "$dest.pre-050"
fi
# Apply only a device-specific ACL and preserve existing device ownership.
echo 'KERNEL=="vcio", SUBSYSTEM=="misc", RUN+="/usr/bin/setfacl -m g:sia-vcio:rw /dev/vcio"' | sudo tee "$rule" >/dev/null
sudo udevadm control --reload-rules
sudo setfacl -m g:sia-vcio:rw /dev/vcio
sudo install -o root -g sia-vcio -m 0700 target/release/sia-perf "$dest.new"
sudo setfacl -m "u:$uid:rx" "$dest.new"
sudo chmod g+s "$dest.new"
sudo setcap cap_perfmon=ep "$dest.new"
sudo mv -fT "$dest.new" "$dest"
python3 - <<'PY'
import subprocess,struct,math
v=struct.unpack('<6d',subprocess.check_output(['/usr/local/libexec/sia-perf','--pi'],input=bytes([15]),timeout=5))
if not math.isfinite(v[0]): raise SystemExit('Firmware did not return status')
print('Firmware flags',hex(int(v[0])),'PMIC C',v[1],'GPU Hz',v[2],'Core V',v[3])
PY
