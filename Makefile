# 常用命令入口（Linux / macOS / CI；Windows 没装 make 的话直接跑 README 里的命令）
PY ?= python

.PHONY: help test test-02 demo clean

help:
	@echo "make test     跑 01 的物理自检（只要 numpy，不需要 GPU / MACE）"
	@echo "make test-02  跑 02 的流程自检（numpy、pandas、scikit-learn）"
	@echo "make demo     先跑 02 的流程自检，再跑合成数据演示（依赖同 02）"

test:
	$(PY) 01-na-ion-md/tests/test_physics.py

test-02:
	$(PY) 02-pv-forecast/tests/test_pipeline.py

demo: test-02
	cd 02-pv-forecast && $(PY) src/demo_synthetic.py --out results

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} +
	rm -rf 01-na-ion-md/runs 02-pv-forecast/runs
