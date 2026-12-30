#!/bin/bash

# 指定 GPU 并行运行多个实验
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_metr-la.yml --data.horizon 48 --runtime.output_dir ./outputs/Spikingformer_horizon=48_metr-la > Spikingformer_horizon=48_metr-la.log &
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_pems-bay.yml --data.horizon 48 --runtime.output_dir ./outputs/Spikingformer_horizon=48_pems-bay > Spikingformer_horizon=48_pems-bay.log &
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_solar.yml --data.horizon 48 --runtime.output_dir ./outputs/Spikingformer_horizon=48_solar > Spikingformer_horizon=48_solar.log &
CUDA_VISIBLE_DEVICES=0 python -m SeqSNN.entry.tsforecast exp/forecast/spikingformer/spikingformer_electricity.yml --data.horizon 48 --runtime.output_dir ./outputs/Spikingformer_horizon=48_electricity > Spikingformer_horizon=48_electricity.log &

# 等待所有后台任务完成
wait
echo "All experiments completed."
