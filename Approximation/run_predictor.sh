mean=1.0
std=2.0
timestep=128
# file="mean_${mean}_std_${std}_timestep_${timestep}"
file="regular_timestep_${timestep}"

# data_dir="./data/${file}/"
data_dir="./data_ivt/${file}/"
train_log_path="./log/${file}.log"
save_checkpoint_dir="./checkpoints/${file}/"

# load_checkpoint_file="./checkpoints/${file}/checkpoint_max.pth"

python predictor.py \
    --data_dir ${data_dir} \
    --train_log_path ${train_log_path} \
    --save_checkpoint_dir ${save_checkpoint_dir} \
    # --load_checkpoint_file ${load_checkpoint_file}