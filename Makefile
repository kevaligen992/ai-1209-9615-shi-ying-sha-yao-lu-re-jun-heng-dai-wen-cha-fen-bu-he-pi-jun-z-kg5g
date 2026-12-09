PYTHONPATH ?= src
PYTHON ?= python3

.PHONY: test demo bench fault-replay serve

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m silica_kiln_pad.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m silica_kiln_pad.cli bench --items 2000 --micro-batch 32

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m silica_kiln_pad.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m silica_kiln_pad.cli serve --host 0.0.0.0 --port 8000
