#!/bin/bash
# 第 1 周：压测 + 偏差图 + 导出查表时钟
python -m src.serving.profile_vllm --out data/profiles/cache_on.csv
python -m src.serving.profile_vllm --no_cache --out data/profiles/cache_off.csv
python -m src.serving.plot_deviation --csv data/profiles/cache_on.csv data/profiles/cache_off.csv
