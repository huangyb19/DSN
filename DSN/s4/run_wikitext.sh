experiment=spikingssm_dsn
timestamp=$(date +'%Y-%m-%d-%H-%M-%S')

python -m train experiment=lm/$experiment wandb=null