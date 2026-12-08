#!/usr/bin/env bash
# Offline provisioning into a new environment using a reviewed, wheel-only lock.
set -eu
if [ "$#" -ne 6 ]; then
  echo 'usage: env_setup.sh MODEL PYTHON NEW_VENV WHEELHOUSE HASHED_LOCK APPROVED_LOCK_SHA256' >&2
  exit 2
fi
case "$1" in pi05|gr00t_n16|cosmos_policy) ;; *) exit 2;; esac
[[ "$3" = /* && "$4" = /* && "$5" = /* ]]
printf '%s  %s\n' "$6" "$5" | sha256sum -c -
[[ ! -e "$3" ]] || { echo '既存venvを検出しました。新しいパスを指定してください。' >&2; exit 1; }
# Reject URL and nested-option requirements even when pip is called with --no-index.
if grep -Eq '://|(^|[[:space:]])(-r|-c|-e|--(index|find-links|extra-index|requirement|constraint)|@)[[:space:]=]|file:' "$5"; then
  echo 'reviewed local wheel requirements only' >&2; exit 2
fi
mkdir "$3"
"$2" -m venv "$3"
"$3/bin/python" -m pip --isolated install --no-index --find-links "$4" --require-hashes --only-binary=:all: -r "$5"
"$3/bin/python" -m pip check
"$3/bin/python" -m pip freeze --all > "$3/stage1-freeze.txt"
