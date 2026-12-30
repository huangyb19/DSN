#!/bin/bash

# 指定 GPU 并行运行多个实验
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_metr-la.yml --data.horizon 6 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=6_metr-la > Spikformer_Sliding_PSN_metr-la6.log &
CUDA_VISIBLE_DEVICES=1 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_metr-la.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=24_metr-la > Spikformer_Sliding_PSN_metr-la24.log &
CUDA_VISIBLE_DEVICES=2 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_metr-la.yml --data.horizon 48 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=48_metr-la > Spikformer_Sliding_PSN_metr-la48.log &
CUDA_VISIBLE_DEVICES=3 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_metr-la.yml --data.horizon 96 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=96_metr-la > Spikformer_Sliding_PSN_metr-la96.log &

# 等待所有后台任务完成
wait
echo "All experiments completed."
