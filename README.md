# Parallel Training in Spiking Neural Networks

**Neural Networks · Accepted December 2026**

Yanbin Huang, Man Yao, Yuqi Pan, Changze Lv, Siyuan Xu, Xiaoqing Zheng, Bo Xu, and Guoqi Li

[Paper](https://doi.org/10.1016/j.neunet.2026.110050) · [Quick start](#quick-start) · [Results](#main-results) · [Experiments](#reproducing-the-experiments) · [Citation](#citation) · [License](LICENSE)

This is the official PyTorch implementation of the **Dynamic Decay Spiking Neuron (DSN)**. DSN uses input-dependent decay to regulate the membrane potential without an explicit reset. This lets a network train across time steps in parallel and run recurrently at inference time.

- **Training speed.** At a sequence length of 16K, DSN achieved a **25.6×** speedup over PSN and a **2.2×** speedup over Sliding PSN in the combined forward and backward passes of the neuron benchmark (Fig. 5).
- **Length extrapolation.** On WikiText-103, a SpikingSSM with DSN trained on **2K** tokens per sequence maintained stable perplexity at evaluation lengths up to **30K** tokens (Fig. 5).
- **Generality.** We evaluate DSN in spiking CNNs, Transformers, and state space models across image classification, event processing, time-series forecasting, reinforcement learning, and language modeling.

## How DSN works

[![LIF uses a spike-triggered reset, while DSN learns an input-dependent decay factor for each time step.](assets/reset_dynamic_decay.png)](assets/reset_dynamic_decay.pdf)

*Figure 4. Membrane potential updates in (a) a leaky integrate-and-fire neuron and (b) DSN. Gray arrows mark the reset path. Green arrows show how the input controls decay.*

In a leaky integrate-and-fire (LIF) neuron, a spike can reset the membrane potential. Computing the next state then depends on the previous firing decision. DSN uses a causal convolution over the input to predict a decay factor $\boldsymbol{\alpha}_t$ for each time step. The membrane potential evolves according to

$$
\mathbf{H}_t = \boldsymbol{\alpha}_t \odot \mathbf{H}_{t-1}
+ (1 - \boldsymbol{\alpha}_t) \odot \mathbf{X}_t.
$$

A large decay factor preserves more of the previous state. A small one gives more weight to the current input. Because the decay factors depend only on the input, the model can compute them for the entire sequence before evaluating the recurrence with a parallel scan. The same equation also gives a recurrent update for inference. See Section 4 and Fig. 4 of the [paper](https://doi.org/10.1016/j.neunet.2026.110050).

## Quick start

The [DSN module](DSN/sequential_cifar/module/dsn.py) and its [Triton kernels](DSN/sequential_cifar/ops/hgrn/) can be used independently of the training scripts. No dataset or checkpoint is required for the examples below.

### Installation

For the accelerated example, use Linux, an NVIDIA GPU with a CUDA 12.1-compatible driver, and a C compiler. From the repository root, create a minimal environment for the neuron module.

```bash
conda create -n dsn python=3.10 pip -y
conda activate dsn
python -m pip install numpy==1.26.0
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install triton==2.2.0 einops==0.8.1 spikingjelly==0.0.0.0.14
cd DSN/sequential_cifar
```

Run the Python examples from `DSN/sequential_cifar/` so that Python can import the local `module` and `ops` packages.

### Parallel training and recurrent inference

The base neuron takes a tensor of shape **[batch, time, features]** and returns spikes of the same shape. This example runs a backward pass and then loads the same weights into the recurrent implementation.

```python
import torch
from module.dsn import DSN

B, T, D = 8, 128, 256
x = torch.randn(B, T, D, device="cuda", requires_grad=True)

parallel = DSN(parallel_only=True, channels=D).cuda()
spikes = parallel(x)
spikes.mean().backward()
assert x.grad is not None

recurrent = DSN(parallel_only=False, channels=D).cuda().eval()
recurrent.load_state_dict(parallel.state_dict())
with torch.no_grad():
    recurrent_spikes = recurrent(x.detach())
recurrent.clear_cache()

assert spikes.shape == recurrent_spikes.shape == x.shape
print(spikes.shape)  # torch.Size([8, 128, 256])
```

- `parallel_only=True` selects the chunked parallel scan. `parallel_only=False` selects the fused recurrent kernel and retains the membrane and convolution states.
- Call `clear_cache()` between independent sequences. The example passes the full sequence to the recurrent kernel in one call. The current PyTorch convolution path can produce different decay factors when called one step at a time.
- `fire_mode="integer"` (default) emits integer spikes from 0 to 4. Use `fire_mode="binary"` for binary spikes with an arctangent surrogate gradient.

<details>
<summary><strong>Inspect the recurrence in plain PyTorch</strong></summary>

This example runs on the CPU in the same environment. It uses the module's learned decay projection and integer spike function, and evaluates the recurrence explicitly. Importing the module still requires Triton, but this example does not compile or launch a Triton kernel.

```python
import torch
from module.dsn import DSN

torch.manual_seed(42)
model = DSN(parallel_only=True, channels=64)
x = torch.randn(2, 32, 64, requires_grad=True)
log_alpha, _ = model.alpha_proj(x)
h = torch.zeros_like(x[:, 0])
states = []
for a, current in zip(log_alpha.exp().unbind(1), x.unbind(1)):
    h = a * h + (1 - a) * current
    states.append(h)

spikes = model.surrogate_function(torch.stack(states, dim=1))
spikes.mean().backward()
assert spikes.shape == x.shape and x.grad is not None
print(spikes.shape)  # torch.Size([2, 32, 64])
```

</details>

## Main results

The following results are from the paper.

<p align="center">
  <a href="assets/time_fwd_bwd.pdf"><img src="assets/time_fwd_bwd.png" width="49%" alt="Forward and backward runtime for PSN, Sliding PSN, and DSN at sequence lengths from 2K to 16K."></a>
  <a href="assets/serial_extrapolation.pdf"><img src="assets/serial_extrapolation.png" width="48%" alt="WikiText-103 perplexity for models trained on 2K tokens and evaluated on sequences up to 30K tokens."></a>
</p>

*Figure 5. The left panel compares forward and backward runtimes. The right panel shows perplexity on WikiText-103 as the sequence length increases. The dashed line marks the training length of 2K tokens. Lower values are better in both plots.*

The reported speedups measure neuron runtime. End-to-end training time also depends on the network, hardware, and data pipeline.

| Neuron | Parallel training | Serial inference | S-CIFAR-10 accuracy ↑ | S-CIFAR-100 accuracy ↑ |
| --- | :---: | :---: | ---: | ---: |
| LIF | No | Yes | 81.50% | 55.45% |
| PLIF | No | Yes | 81.50% | 54.44% |
| PSN | Yes | No | 88.45% | 62.21% |
| Sliding PSN | Yes | Yes | 86.70% | 62.11% |
| **DSN** | **Yes** | **Yes** | **90.10%** | **64.70%** |

*Table 4. Sequential CIFAR uses 32 time steps. Each image column forms one step.*

| Benchmark | Model or setting | Metric | DSN result | Paper |
| --- | --- | --- | ---: | --- |
| ImageNet | SEW-ResNet18, T = 4 | Accuracy ↑ | 68.21% | Table 5 |
| CIFAR10-DVS | VGGSNN, T = 4 / 8 | Accuracy ↑ | 83.90% / 85.30% | Table 5 |
| METR-LA, PEMS-BAY, Solar | iSpikformer | Mean R² ↑ / RSE ↓ | 0.711 / 0.526 | Table 6 |
| InvertedDoublePendulum-v4 | Proxy Target | Return ↑ | 9354 ± 1 | Table 7 |
| Hopper-v4 | Proxy Target | Return ↑ | 3565 ± 68 | Table 7 |
| Walker2d-v4 | Proxy Target | Return ↑ | 4436 ± 196 | Table 7 |
| WikiText-103 | SpikingSSM, 75.5M parameters | Perplexity ↓ | 28.50 | Table 8 |

On Sequential CIFAR-10 and CIFAR-100, DSN also achieved spike firing rates of **12.38%** and **13.24%**, respectively (Table 9).

## Reproducing the experiments

[Approximation](Approximation/) contains the synthetic experiments on fitting LIF dynamics. [DSN](DSN/) contains six experiment directories covering the five task categories. The links below point to the implementations and configurations used for each experiment.

### Environments

The [environment files](envs/) record the original Linux environments, including machine-specific Conda prefixes. Use them as dependency references and set the installation path for your machine. Individual tasks may require additional packages and datasets.

| Environment | Python | PyTorch | CUDA build | Triton |
| --- | --- | --- | --- | --- |
| [Main experiments](envs/hyb_reset.yaml) | 3.10 | 2.2.0 | cu121 | 2.2.0 |
| [WikiText-103](envs/hyb_s4.yaml) | 3.10 | 2.3.0 | cu121 | 2.3.0 |

### Experiment guide

| Paper | Experiment | Code and configuration |
| --- | --- | --- |
| Fig. 5 | Training efficiency | [Forward and backward benchmark](DSN/sequential_cifar/speed.py) · [Serial inference benchmark](DSN/sequential_cifar/speed_serial.py) |
| Fig. 5, Table 8 | WikiText-103 and length extrapolation | [SpikingSSM configuration](DSN/s4/configs/experiment/lm/spikingssm_dsn.yaml) · [DSN layer](DSN/s4/src/models/spike/modules/dsn.py) |
| Tables 2–4, 9 | Neuron design, Sequential CIFAR, and firing rates | [Neuron](DSN/sequential_cifar/module/dsn.py) · [Network](DSN/sequential_cifar/model/SCIFARNet.py) · [Training](DSN/sequential_cifar/train_secf10.py) · [Evaluation](DSN/sequential_cifar/eval.py) |
| Table 5 | ImageNet | [SEW-ResNet](DSN/imagnet/sew_resnet.py) · [Training](DSN/imagnet/train.py) |
| Table 5 | CIFAR10-DVS | [Data preparation](DSN/cifar10dvs/readme.md) · [Training](DSN/cifar10dvs/train_vgg.py) |
| Table 6 | Time-series forecasting | [SeqSNN](DSN/timeseries_forcasting/seqsnn_qif/) · [DSN configurations](DSN/timeseries_forcasting/seqsnn_qif/exp/forecast/dsn/) |
| Table 7 | Reinforcement learning | [Proxy Target](DSN/rl/Proxy-Target/) · [Training](DSN/rl/Proxy-Target/main.py) · [DSN layer](DSN/rl/Proxy-Target/dsn/dsn.py) |
| Appendix D | Approximating LIF dynamics | [Signal generator](Approximation/generator.py) · [Predictor](Approximation/predictor.py) · [Configuration](Approximation/config.yml) |

### Example commands

Start each command block at the repository root with the corresponding environment active. Replace dataset paths and GPU indices in the original experiment scripts before running them.

**WikiText-103.** After preparing WikiText-103 for [S4](DSN/s4/), launch training with a context length of 2,048 tokens. The 30K extrapolation result requires a separate evaluation on longer sequences.

```bash
cd DSN/s4
python -m train experiment=lm/spikingssm_dsn wandb=null
```

**Time-series forecasting.** For a 24-step forecast with Spikformer on METR-LA, place the dataset at `data/LSTNet_ts/metr-la.h5` relative to the SeqSNN directory. Table 6 covers horizons of 6, 24, 48, and 96 steps and averages results over three seeds.

```bash
cd DSN/timeseries_forcasting/seqsnn_qif
python -m SeqSNN.entry.tsforecast exp/forecast/dsn/spikformer_dsn_metr_la.yml --data.horizon 24
```

**Reinforcement learning.** Follow the [Proxy Target setup instructions](DSN/rl/Proxy-Target/README.md) and select the DSN actor explicitly.

```bash
cd DSN/rl/Proxy-Target
python main.py --env Hopper-v4 --proxy Yes --spiking_neurons DSN --seed 42
```

<details>
<summary><strong>Sequential CIFAR training settings (Table 4)</strong></summary>

The training entry point currently requires a missing registry dependency, described below. Once that dependency is resolved, the DSN settings for Sequential CIFAR-10 are

```bash
cd DSN/sequential_cifar
python train_secf10.py -device cuda:0 -data-dir ./data/CIFAR10 \
    -net scifar -neu dsn -channels 128 -P 32 -amp \
    -opt adamw -lr 0.001 -batch-size 128 -epochs 256
```

For Sequential CIFAR-100, add `-class-num 100` and change `-data-dir` to `./data/CIFAR100`. The data loader downloads the dataset if needed. The training script prints the checkpoint directory and saves the best model as `checkpoint_max.pth`.

</details>

### Reproduction notes

- **Timing.** The default benchmark compares Sliding PSN and DSN at 16K. Enable `run_psn(T, B, D)` in `speed.py` for the PSN comparison and vary `T` over 2K, 4K, 8K, and 16K for Fig. 5.
- **Sequential CIFAR.** The [training registry](DSN/sequential_cifar/module/registry.py) imports `ops.spiking_neuron.FusedLIFLayer`, which is missing from this snapshot. This blocks the training entry point. The standalone DSN examples above do not use the registry.
- **ImageNet.** Table 5 reports SEW-ResNet18 at four time steps. The bundled launch script selects SEW-ResNet34 at one step, and the model constructor references an undefined `DynamicPSNforCifar`. The current script cannot reproduce that row as written.
- **CIFAR10-DVS.** The loader expects the modified SpikingJelly dataset under `sj/` and pre-split frames under `data/CIFAR10DVS/`. Select `-method DSN` and use `-T 4` or `-T 8` for the paper settings. The local dataset guide also includes PSN baseline commands.

## Citation

If you use DSN in your research, please cite our paper.

```bibtex
@article{huang2026parallel,
  title   = {Parallel Training in Spiking Neural Networks},
  author  = {Huang, Yanbin and Yao, Man and Pan, Yuqi and Lv, Changze and
             Xu, Siyuan and Zheng, Xiaoqing and Xu, Bo and Li, Guoqi},
  journal = {Neural Networks},
  year    = {2026},
  doi     = {10.1016/j.neunet.2026.110050}
}
```

## Acknowledgements

We thank the authors of [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) for the HGRN kernels and the developers of SpikingJelly, PSN, TEBN, GLIF, S4, [SeqSNN](https://github.com/microsoft/SeqSNN), and [Proxy Target](https://github.com/xuzijie32/Proxy-Target) for the implementations and experimental frameworks used in this work.

## License

This project is released under the [Apache License 2.0](LICENSE). Third-party components retain their respective licenses and copyright notices.
