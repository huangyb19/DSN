# DSN decay visualization

This script selects three samples from each class in the test set, combines them into a batch, and runs the batch in evaluation mode. It uses forward hooks to capture the input `x`, `alpha`, and output `s` of each DSN layer. A total of 30 samples are selected for CIFAR-10.

## Usage

Run the following command from the `sequential_cifar` directory:

```bash
python visualization_decay/visualize_decay.py \
  -data-dir /path/to/CIFAR10 \
  -resume /path/to/checkpoint_max.pth \
  -device cuda:0 \
  -batch-size 128 \
  -channels 128 \
  -class-num 10 \
  -net scifar
```

Samples are ordered by class, with exactly three samples per class. Therefore, for CIFAR-10, `sample_0` through `sample_2` belong to class 0, `sample_3` through `sample_5` belong to class 1, and so on. The output directory is structured as follows:

```text
visualization_decay/outputs/
└── checkpoint_max/
    └── batch_0/
        └── sample_x/
            └── layer_x/
                ├── decay.csv
                ├── x.csv
                ├── s.csv
                ├── heatmaps.png
                └── heatmaps.svg
```

`decay.csv` contains only the first 32 channels of `torch.exp(alpha)`.

`x.csv` stores only the first 32 channels of the input `x`. The input heatmap uses symmetric limits centered at 0 so that negative and positive values are displayed separately.

`s.csv` stores only the first 32 channels of the output `s`. The values in the CSV file are integers, and the output heatmap range is fixed from 0 to 4.

`heatmaps.png` and `heatmaps.svg` contain the same content. From top to bottom, they show the `input signal heatmap`, `dynamic decay heatmap`, and `spike output heatmap`. The horizontal axis represents time steps, and the vertical axis represents channels. The plotting range for dynamic decay is fixed from 0 to 1. The spike output uses five discrete colors corresponding to 0, 1, 2, 3, and 4.

The decay frequency distribution for each layer of each sample is calculated using all channels. The results are saved as follows:

```text
visualization_decay/outputs/variance/
└── checkpoint_max/
    └── sample_x/
        ├── decay_distribution_layers_0_5.png
        ├── decay_distribution_layers_0_5.svg
        ├── decay_distribution_layer_6.png
        └── decay_distribution_layer_6.svg
```

Layers 0 through 5 are arranged in a two-row, three-column layout in a single image, while Layer 6 is saved separately. The overall image title is `Dynamic Decay Frequency Distribution`, and each square subplot is titled `Layer x`. Both axes of the frequency distribution are fixed from 0 to 1. The horizontal axis is divided into 50 bins, while the vertical axis represents the proportion of decay values in each bin relative to all decay values for that sample and layer.

Debug mode runs, saves, and visualizes only the first sample in the test set:

```bash
bash visualization_decay/run.sh --debug
```

Before each run, the script clears the `batch_0` directory for the current checkpoint and its corresponding variance directory. This prevents stale files from other modes from being mixed into the current output.

When using CIFARNet, set `-net` to `cifar` and specify the number of time steps with `-T`.
