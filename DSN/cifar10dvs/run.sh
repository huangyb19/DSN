# torchrun --nproc_per_node=2 train_vgg.py -b 32 --epochs 200 -method DSN -TET -T 10


python train_vgg.py -b 32 --epochs 200 -method DSN -TET -T 10 -opt AdamW --lr 0.001
CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29505 train_vgg.py -b 32 --epochs 200 -method DSN -TET -T 8 -opt AdamW --lr 0.001

CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29502 train_vgg.py -b 32 --epochs 200 -method DSN -TET -T 10

CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29502 train_vgg.py -b 32 --epochs 200 -method PSN -TET -T 10

CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29510 train_vgg.py -b 32 --epochs 200 -method PSN -TET -T 4