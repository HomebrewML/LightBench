#!/usr/bin/env bash
set -euo pipefail

rm -rf dist/ build/ *.egg-info/
python -m build
python -m twine check dist/*
python -m twine upload dist/*
rm -rf dist/ build/ *.egg-info/
