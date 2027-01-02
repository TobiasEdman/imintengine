#!/bin/bash
# Store the Lantmäteriet (Geotorget) download login for ImintEngine.
#
# Writes LANTMATERIET_USER and LANTMATERIET_PASSWORD into the main checkout's
# config/environments/<env>.env (gitignored; read by imint.config.secrets via
# load_env), after testing them with a one-byte ranged GET of a Lantmäteriet
# höjddata file. Prints only the HTTP status. The password is read without echo
# and passed to curl on stdin, never on a command line.
#
#   scripts/set_lantmateriet_login.sh [dev|test|prod]   (default: $IMINT_ENV or dev)
#
# Status 2026-12-17: no login we hold passes yet. A personal Geotorget login
# gets HTTP 403, and we have no systemkonto with the right. Until we do, order
# the DTM from SLU GET instead (see scripts/download_lantmateriet_dtm.py).
set -euo pipefail

ENV_NAME=${1:-${IMINT_ENV:-dev}}
case "$ENV_NAME" in dev|test|prod) ;; *) echo "usage: $0 [dev|test|prod]"; exit 2;; esac
# The main checkout's env file: imint.config.env reads it for code run from the main
# checkout, and scripts/download_lantmateriet_dtm.py reads it with --env-file.
ROOT=$(dirname "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)")
ENV_FILE="$ROOT/config/environments/$ENV_NAME.env"
# A Markhöjdmodell grid 1+ tile (STAC collection dtm-cog), used only to test the login.
PROBE_URL=https://dl1.lantmateriet.se/hojd/data/grid/mhm/65_5/m650_51.tif

[ -f "$ENV_FILE" ] || { echo "ABORT: $ENV_FILE does not exist (copy config/environments/template.env first)"; exit 1; }
git -C "$ROOT" check-ignore -q "$ENV_FILE" || { echo "ABORT: $ENV_FILE is not gitignored"; exit 1; }
read -r -p "Lantmäteriet username: " user
read -r -s -p "Lantmäteriet password: " pass; echo
[ -n "$user" ] && [ -n "$pass" ] || { echo "ABORT: empty username or password"; exit 1; }
case "$user$pass" in *"'"*) echo "ABORT: a single quote in the username or password is not supported"; exit 1;; esac

curl_quote() { local s=${1//\\/\\\\}; printf '%s' "${s//\"/\\\"}"; }   # escape \ and " for curl -K
status=$(printf 'user = "%s:%s"\n' "$(curl_quote "$user")" "$(curl_quote "$pass")" \
         | curl -sS -K - -r 0-0 -o /dev/null -w '%{http_code}' "$PROBE_URL" || true)   # 000 if unreachable
echo "GET (1 byte) $PROBE_URL -> HTTP $status"
case "$status" in
  200|206) ;;
  401) echo "Not stored: wrong username or password."; exit 1;;
  403) echo "Not stored: the login works but has no access to the product. Order"
       echo "'Markhöjdmodell Nedladdning, grid 1+' in Geotorget first (free open data). An"
       echo "organisation must use its system account (systemkonto) that holds the access,"
       echo "not a personal Geotorget login."; exit 1;;
  *)   echo "Not stored: unexpected HTTP $status (expected 200 or 206)."; exit 1;;
esac

# The new file is built outside the repository (a temp file next to the env file
# would not be gitignored) and removed if anything fails before it is moved.
# mktemp creates it with mode 600.
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
grep -v -E '^(LANTMATERIET_USER|LANTMATERIET_PASSWORD)=' "$ENV_FILE" > "$tmp" || [ $? -eq 1 ]   # 1 = no other lines; 2 = read error
printf "LANTMATERIET_USER='%s'\nLANTMATERIET_PASSWORD='%s'\n" "$user" "$pass" >> "$tmp"
mv "$tmp" "$ENV_FILE"
chmod 600 "$ENV_FILE"
echo "Stored LANTMATERIET_USER and LANTMATERIET_PASSWORD in $ENV_FILE"
