.PHONY: download start

# everything runs through .venv/bin/* directly, so no `source .venv/bin/activate` is needed
PY        := .venv/bin/python
UV        ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
CKPT      := checkpoints/deformer_m.pt
CKPT_SHA  := 71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae
UPSTREAM  := https://github.com/facebookresearch/DeFormer.git
UPSTREAM_REV := 5adac7a
HOST      ?= 127.0.0.1
PORT      ?= 8000
OPEN      ?= 1
# browser URL: 0.0.0.0 is a bind address, not a reachable one
URL       := http://$(if $(filter 0.0.0.0,$(HOST)),127.0.0.1,$(HOST)):$(PORT)/

# code + Python env + DeFormer-M checkpoint (checksum-verified)
download: .venv/.installed $(CKPT)

# web UI on http://$(HOST):$(PORT); the model loads and compiles at startup (~1 min the first time).
# Opens the page in a browser once the server answers (OPEN=0 to skip).
start: .venv/.installed
	@test -f $(CKPT) || { echo "$(CKPT) missing: run 'make download' first"; exit 1; }
	@if [ "$(OPEN)" = 1 ]; then \
	  ( for i in $$(seq 120); do \
	      curl -fs -o /dev/null $(URL) && exec $(PY) -m webbrowser -t $(URL) >/dev/null 2>&1; sleep 0.5; \
	    done ) & \
	fi
	HOST=$(HOST) PORT=$(PORT) $(PY) app/server.py

DeFormer/pyproject.toml:
	git clone $(UPSTREAM) DeFormer
	git -C DeFormer checkout -q $(UPSTREAM_REV)

.venv/.installed: DeFormer/pyproject.toml
	test -x $(PY) || $(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PY) -e ./DeFormer fastapi uvicorn python-multipart huggingface_hub
	touch $@

$(CKPT): .venv/.installed
	.venv/bin/hf download facebook/DeFormer deformer_m.pt --local-dir checkpoints
	echo "$(CKPT_SHA)  $(CKPT)" | sha256sum -c -
