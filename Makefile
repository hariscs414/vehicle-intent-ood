PY ?= python
export PYTHONPATH := src
.PHONY: data baseline transformer onnx test demo

data:            ## build (synthetic) dataset or: make data CSV=path/to/dataset.csv
	$(PY) -m vehicle_intent prepare-data $(if $(CSV),--csv $(CSV),)

baseline:        ## CPU baseline (TF-IDF + LR) -- trains in seconds
	$(PY) -m vehicle_intent train --backend sklearn --out artifacts/sklearn
	$(PY) -m vehicle_intent evaluate --artifact artifacts/sklearn --report-dir reports/sklearn

transformer:     ## fine-tune DistilBERT (GPU recommended; ~minutes on a T4)
	$(PY) -m vehicle_intent train --backend transformer --out artifacts/distilbert
	$(PY) -m vehicle_intent evaluate --artifact artifacts/distilbert --report-dir reports/distilbert

onnx:            ## export + int8-quantise + recalibrate + evaluate
	$(PY) -m vehicle_intent export-onnx --artifact artifacts/distilbert --out artifacts/distilbert_onnx
	$(PY) -m vehicle_intent evaluate --artifact artifacts/distilbert_onnx --report-dir reports/distilbert_onnx

test:
	$(PY) -m pytest -q

demo:
	$(PY) -m vehicle_intent predict --artifact artifacts/$(or $(ART),sklearn) "yes i own a honda" "uh no i just ride a bike" "what do you mean by vehicle" "ka blo tun shi"
