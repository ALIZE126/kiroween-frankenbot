#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/frankenbot ]; then
  echo 'First follow README.zh-CN.md to install the project into .venv.'
  exit 1
fi
exec .venv/bin/frankenbot demo "$@"
