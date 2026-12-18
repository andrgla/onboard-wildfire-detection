#!/usr/bin/env bash
# Engangsoppsett PÅ Jetson Nano, kjøres av brukeren selv (ber om passordet):
#     ssh -t jetson 'sudo bash ~/edge/setup_bench_sudo.sh'
# 1. Lar brukeren kjøre akkurat jetson_clocks, nvpmodel, tegrastats og date uten passord, så agenten kan
#    følge benchmark-protokollen (låse klokker, bytte effektmodus, måle effekt, rette klokka) uten å
#    noensinne se passordet. Ingenting annet får sudo uten passord.
# 2. Slår av skrivebordet ved oppstart (frigjør ~0.8 GB av 4 GB delt minne). Angres med
#    `sudo systemctl set-default graphical.target`.
set -euo pipefail
USER_NAME=${SUDO_USER:?kjør med sudo}
FILE=/etc/sudoers.d/thesis-bench

cat > "$FILE.tmp" <<EOF
# Benchmark-verktøy for masteroppgaven (model/edge/setup_bench_sudo.sh). Slett fila for å angre.
$USER_NAME ALL=(root) NOPASSWD: /usr/bin/jetson_clocks, /usr/sbin/nvpmodel, /usr/bin/tegrastats, /bin/date
EOF
chmod 440 "$FILE.tmp"
visudo -cf "$FILE.tmp" >/dev/null           # aldri installer en ugyldig sudoers-fil
mv "$FILE.tmp" "$FILE"
echo "sudoers: $FILE"

systemctl set-default multi-user.target
echo "skrivebordet er slått av fra neste oppstart. Restart nå med: sudo reboot"
