# Thin dispatcher -> tasks.py (stdlib-only, cross-platform; the source of truth).
# `make <target>` runs `python tasks.py <target> $(ARGS)`; make-line variables
# (HOST=0.0.0.0 PORT=9000 OPEN=0 DEFORMER_COMPILE=0) are exported as env vars.
#
#   make download   upstream DeFormer (pinned) + .venv + sha256-verified checkpoint
#   make test       tests/ (pytest, CPU only): make test ARGS='-k url'
#   make start      web UI on http://127.0.0.1:8417 (next free port if busy), opened in the browser

.DEFAULT_GOAL := help
.SUFFIXES:
MAKEFLAGS += --no-builtin-rules

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
# the venv's interpreter once it exists; before that (first `make download`) a uv-managed 3.12
PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),$(UV) run --no-project --python 3.12 python)

export

.PHONY: help FORCE
help:
	@$(PY) tasks.py --help

FORCE:
Makefile: ;

%: FORCE
	@$(PY) tasks.py $@ $(ARGS)
