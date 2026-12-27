#!/bin/bash
# 编排：等 CEC2010 全部完成 -> 启动 CEC2013 -> 等 CEC2013 完成
cd /home/user/Doubao/chats/38449228989142274/rci_pso

while ! grep -q "全部完成" log_cec2010.txt 2>/dev/null; do
    sleep 30
done
echo "$(date '+%F %T'): CEC2010 全部完成，启动 CEC2013" >> orchestrator.log

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 -W ignore run_experiment.py --suite cec2013 --runs 1 --workers 2 \
    > log_cec2013.txt 2>&1 &

while ! grep -q "全部完成" log_cec2013.txt 2>/dev/null; do
    sleep 30
done
echo "$(date '+%F %T'): CEC2013 全部完成" >> orchestrator.log
