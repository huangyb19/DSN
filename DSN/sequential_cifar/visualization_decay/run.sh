python visualization_decay/visualize_decay.py \
  -data-dir /path/to/dataset \
  -resume /path/to/checkpoint.pth \
  -device cuda:0 \
  -batch-size 128 \
  -channels 128 \
  -class-num 10 \
  -net scifar \
  "$@"
