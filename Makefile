# 常用命令入口（Linux / macOS / CI；Windows 没装 make 的话直接跑 README 里的命令）
PY ?= python

.PHONY: help test demo clean

help:
	@echo "make test  跑 01 的物理自检（只要 numpy，不需要 GPU / MACE）"
	@echo "make demo  跑 02 的合成数据演示（需要 numpy、pandas、scikit-learn）"

test:
	$(PY) 01-na-ion-md/tests/test_physics.py

demo:
	cd 02-pv-forecast && $(PY) src/demo_synthetic.py --out results

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} +
	rm -rf 01-na-ion-md/runs 02-pv-forecast/runs
