export TRITON_CACHE_DIR='/path/to/triton/cache'
export DATASET_DIR='/path/to/dataset'

# scifar 10
# relu
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 128 -epochs 256 -neu relu
# lif
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 128 -epochs 256 -neu lif -net scifar -use_timer
# plif
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 128 -epochs 256 -neu plif -net scifar
# psn
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 128 -epochs 256 -neu psn -net scifar 
# mpsn
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 128 -epochs 256 -neu mpsn -P 32
# mspsn
python train_secf10.py -data-dir $DATASET_DIR -amp -opt adamw -lr 0.001 -channels 128 -epochs 256 -neu mspsn -P 32 
# dsn
python train_secf10.py -data-dir $DATASET_DIR -amp -opt adamw -channels 128 -lr 0.001 -epochs 256 -neu dsn -P 32 -net scifar
# s4d
python train_secf10.py -data-dir $DATASET_DIR -net s4d -amp \
  -opt adamw -lr 0.001 -channels 176 -epochs 256 \
  -s4d-state 64 -s4d-layers 6 -s4d-dropout 0.1
# gru
python train_secf10.py \
  -data-dir $DATASET_DIR \
  -net scifar -neu gru \
  -amp -opt adamw -lr 0.001 \
  -channels 128 -epochs 256


# scifar 100
# lif
python train_secf10.py -data-dir $DATASET_DIR -class-num 100 -amp -opt sgd -channels 128 -epochs 256 -neu lif -net scifar 
# psn
python train_secf10.py -data-dir $DATASET_DIR -class-num 100 -amp -opt sgd -channels 128 -epochs 256 -neu psn -net scifar -use_timer
# mspsn
python train_secf10.py -data-dir $DATASET_DIR -class-num 100 -amp -opt adamw -lr 0.001 -channels 128 -epochs 256 -neu mspsn -P 32 -net scifar 
# dsn
python train_secf10.py -data-dir $DATASET_DIR -class-num 100 -amp -opt adamw -channels 128 -lr 0.001 -epochs 256 -neu dsn -P 32 -net scifar 
# s4d
python train_secf10.py -data-dir $DATASET_DIR -class-num 100 -net s4d -amp \
  -opt adamw -lr 0.001 -channels 176 -epochs 256 \
  -s4d-state 64 -s4d-layers 6 -s4d-dropout 0.1
# gru
python train_secf10.py \
  -data-dir $DATASET_DIR \
  -class-num 100 \
  -net scifar -neu gru \
  -amp -opt adamw -lr 0.001 \
  -channels 128 -epochs 256

# eval
python eval.py -data-dir $DATASET_DIR -amp -opt adamw -channels 128 -lr 0.001 -epochs 256 -neu dsn -P 32 -net scifar -use_timer \
  -resume ./checkpoints/dsn_class10_e256_b128_adamw_lr0.001_c128_amp_P32/20xx-xx-xx-xx-xx-xx/checkpoint_max.pth


# cifar 10
# lif
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 256 -epochs 1024 -T 4 -neu lif -batch-size 128 -net cifar
# psn
python train_secf10.py -data-dir $DATASET_DIR -amp -opt sgd -channels 4 -epochs 256 -T 4 -neu psn -batch-size 1 -net cifar -use_timer
# dpsn
python train_secf10.py -data-dir $DATASET_DIR -amp -opt adamw -channels 4 -lr 0.001 -epochs 256 -T 4 -neu dpsn -P 32 -batch-size 1 -net cifar -use_timer
