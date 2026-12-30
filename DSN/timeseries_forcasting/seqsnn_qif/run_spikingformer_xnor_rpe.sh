#!/bin/bash

# 指定 GPU 并行运行多个实验
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_gray_metr-la.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_gray_horizon=24_metr-la > Spikingformer_gray_metr-la24.log &
CUDA_VISIBLE_DEVICES=1 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_gray_pems-bay.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_gray_horizon=24_pems-bay > Spikingformer_gray_horizon=24_pems-bay.log &
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_gray_solar.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_gray_horizon=24_solar > Spikingformer_gray_horizon=24_solar.log &
CUDA_VISIBLE_DEVICES=1 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_gray_electricity.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_gray_horizon=24_electricity > Spikingformer_gray_horizon=24_electricity.log &

CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_log_metr-la.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_log_horizon=24_metr-la > Spikingformer_log_horizon=24_metr-la.log &
CUDA_VISIBLE_DEVICES=1 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_log_pems-bay.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_log_horizon=24_pems-bay > Spikingformer_log_horizon=24_pems-bay.log &
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_log_solar.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_log_horizon=24_solar > Spikingformer_log_horizon=24_solar.log &
CUDA_VISIBLE_DEVICES=1 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_log_electricity.yml --data.horizon 24 --runtime.output_dir ./outputs/Spikingformer_log_horizon=24_electricity > Spikingformer_log_horizon=24_electricity.log &

# 等待所有后台任务完成
wait
echo "All experiments completed."
