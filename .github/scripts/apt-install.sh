#!/usr/bin/env bash
# Install Debian packages on a CI runner, riding out a mirror caught mid-sync.
#
# A mirror that is syncing serves an index that names package versions it no longer has (404 on
# fetch) or an index of the wrong size. Neither is fixed by retrying the same fetch: the index has to
# be read again. So each attempt refreshes the index and installs, and a failed one waits before the
# next. Any other failure -- a misspelt package -- fails all attempts the same way, and then the step.
#
#   apt-install.sh PACKAGE...
set -euo pipefail

sudo=""
[ "$(id -u)" -eq 0 ] || sudo="sudo"
attempts=4
for attempt in $(seq 1 "$attempts"); do
  if $sudo apt-get -o Acquire::Retries=3 update \
    && $sudo apt-get -o Acquire::Retries=3 install -y --no-install-recommends "$@"; then
    exit 0
  fi
  if [ "$attempt" -lt "$attempts" ]; then
    echo "apt-install: attempt $attempt of $attempts failed; reading the index again in $((attempt * 30)) s" >&2
    sleep $((attempt * 30))
  fi
done
echo "apt-install: the packages did not install in $attempts attempts" >&2
exit 1
