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

# code + Python env + DeFormer-M checkpoint (checksum-verified)
download: .venv/.installed $(CKPT)

# web UI on http://$(HOST):$(PORT); the model loads and compiles at startup (~1 min the first time)
start: .venv/.installed
	@test -f $(CKPT) || { echo "$(CKPT) missing: run 'make download' first"; exit 1; }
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
