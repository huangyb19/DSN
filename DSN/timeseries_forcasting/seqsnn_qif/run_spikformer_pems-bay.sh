#!/bin/bash

# 指定 GPU 并行运行多个实验
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_pems-bay.yml --data.horizon 6 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=6_pems-bay > Spikformer_Sliding_PSN_pems-bay6.log &
CUDA_VISIBLE_DEVICES=1 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_pems-bay.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=24_pems-bay > Spikformer_Sliding_PSN_pems-bay24.log &
CUDA_VISIBLE_DEVICES=2 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_pems-bay.yml --data.horizon 48 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=48_pems-bay > Spikformer_Sliding_PSN_pems-bay48.log &
CUDA_VISIBLE_DEVICES=3 python -m SeqSNN.entry.tsforecast exp/forecast/spikformer/spikformer_sliding_psn_pems-bay.yml --data.horizon 96 --runtime.output_dir ./outputs/Spikformer_Sliding_PSN_horizon=96_pems-bay > Spikformer_Sliding_PSN_pems-bay96.log &

# 等待所有后台任务完成
wait
echo "All experiments completed."
