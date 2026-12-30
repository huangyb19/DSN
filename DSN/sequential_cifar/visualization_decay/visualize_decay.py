import argparse
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from dataset.dataset_cifar import get_test_dataloader
from model import CIFARNet, SCIFARNet
from module.dsn import DSN, DynamicDecay


def save_heatmaps(x, decay, s, path):
    x_limit = np.abs(x).max()
    spike_cmap = plt.get_cmap('viridis', 5)
    spike_norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), spike_cmap.N)

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), constrained_layout=True)
    images = [
        axes[0].imshow(x.T, aspect='auto', origin='lower', vmin=-x_limit, vmax=x_limit, cmap='coolwarm'),
        axes[1].imshow(decay.T, aspect='auto', origin='lower', vmin=0, vmax=1, cmap='viridis'),
        axes[2].imshow(s.T, aspect='auto', origin='lower', cmap=spike_cmap, norm=spike_norm),
    ]
    titles = ['Input Signal Heatmap', 'Dynamic Decay Heatmap', 'Spike Output Heatmap']

    for ax, image, title in zip(axes, images, titles):
        ax.set_title(title, fontsize=20)
        ax.set_xlabel('Time step', fontsize=17)
        ax.set_ylabel('Channel', fontsize=17)
        ax.tick_params(axis='both', labelsize=15)
        ticks = range(5) if title == 'Spike Output Heatmap' else None
        colorbar = fig.colorbar(image, ax=ax, ticks=ticks, fraction=0.025, pad=0.02)
        colorbar.ax.tick_params(labelsize=15)

    plt.savefig(path, dpi=200, bbox_inches='tight', pad_inches=0.05)
    plt.savefig(path.with_suffix('.svg'), bbox_inches='tight', pad_inches=0.05)
    plt.close()


def plot_decay_distribution(ax, decay, layer_index):
    frequency, bins = np.histogram(decay.reshape(-1), bins=50, range=(0, 1))
    frequency = frequency / frequency.sum()
    centers = (bins[:-1] + bins[1:]) / 2

    ax.bar(centers, frequency, width=bins[1] - bins[0])
    ax.set_title(f'Layer {layer_index}', fontsize=17)
    ax.set_xlabel('Dynamic Decay', fontsize=15)
    ax.set_ylabel('Frequency', fontsize=15)
    ax.tick_params(axis='both', labelsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal', adjustable='box')


def save_decay_distributions(decays, layer_indices, path, rows, columns, figsize):
    fig, axes = plt.subplots(rows, columns, figsize=figsize, constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.02, wspace=0.02)
    fig.suptitle('Dynamic Decay Frequency Distribution', fontsize=22)
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, decay, layer_index in zip(axes, decays, layer_indices):
        plot_decay_distribution(ax, decay, layer_index)

    plt.savefig(path, dpi=200, bbox_inches='tight', pad_inches=0.05)
    plt.savefig(path.with_suffix('.svg'), bbox_inches='tight', pad_inches=0.05)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize decay values of DSN layers')
    parser.add_argument('-device', default='cuda:0')
    parser.add_argument('-batch-size', default=128, type=int)
    parser.add_argument('-j', default=4, type=int)
    parser.add_argument('-data-dir', required=True, type=str)
    parser.add_argument('-resume', required=True, type=str)
    parser.add_argument('-channels', default=128, type=int)
    parser.add_argument('-class-num', default=10, type=int)
    parser.add_argument('-net', default='scifar', choices=['scifar', 'cifar'])
    parser.add_argument('-T', default=32, type=int)
    parser.add_argument('-output-dir', default=Path(__file__).parent / 'outputs', type=Path)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    test_data_loader = get_test_dataloader(args)

    if args.net == 'scifar':
        net = SCIFARNet(channels=args.channels, neuron_name='dsn', class_num=args.class_num)
    else:
        net = CIFARNet(channels=args.channels, neuron_name='dsn', class_num=args.class_num, T=args.T)

    checkpoint = torch.load(args.resume, map_location=args.device)
    net.load_state_dict(checkpoint['net'])
    net.to(args.device)
    net.eval()

    decay_values = []
    dsn_values = []

    def save_decay(module, inputs, output):
        alpha = output[0]
        decay_values.append(torch.exp(alpha).detach().cpu())

    def save_dsn(module, inputs, output):
        x = inputs[0][:, :, :32].detach().cpu()
        s = output[:, :, :32].detach().to(torch.int64).cpu()
        dsn_values.append((x, s))

    for module in net.modules():
        if isinstance(module, DynamicDecay):
            module.register_forward_hook(save_decay)
        elif isinstance(module, DSN):
            module.register_forward_hook(save_dsn)

    if args.debug:
        img, _ = next(iter(test_data_loader))
        img = img[:1]
    else:
        selected_samples = [[] for _ in range(args.class_num)]
        for img, label in test_data_loader:
            for sample, sample_label in zip(img, label):
                sample_label = sample_label.item()
                if len(selected_samples[sample_label]) < 3:
                    selected_samples[sample_label].append(sample)
            if all(len(samples) == 3 for samples in selected_samples):
                break

        img = torch.stack([sample for samples in selected_samples for sample in samples])

    with torch.no_grad():
        net(img.to(args.device))

    checkpoint_name = Path(args.resume).stem
    batch_dir = args.output_dir / checkpoint_name / 'batch_0'
    variance_dir = args.output_dir / 'variance' / checkpoint_name
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    if variance_dir.exists():
        shutil.rmtree(variance_dir)

    for layer_index, decay in enumerate(decay_values):
        x, s = dsn_values[layer_index]
        for sample_index in range(decay.shape[0]):
            layer_dir = batch_dir / f'sample_{sample_index}' / f'layer_{layer_index}'
            layer_dir.mkdir(parents=True, exist_ok=True)

            sample_decay_all = decay[sample_index].float().numpy()
            sample_decay = sample_decay_all[:, :32]
            sample_x = x[sample_index].float().numpy()
            sample_s = s[sample_index].numpy()
            np.savetxt(layer_dir / 'decay.csv', sample_decay, delimiter=',', fmt='%.6f')
            np.savetxt(layer_dir / 'x.csv', sample_x, delimiter=',', fmt='%.6f')
            np.savetxt(layer_dir / 's.csv', sample_s, delimiter=',', fmt='%d')

            save_heatmaps(sample_x, sample_decay, sample_s, layer_dir / 'heatmaps.png')

    for sample_index in range(decay_values[0].shape[0]):
        sample_decays = [decay[sample_index].float().numpy() for decay in decay_values]
        distribution_dir = variance_dir / f'sample_{sample_index}'
        distribution_dir.mkdir(parents=True, exist_ok=True)
        save_decay_distributions(
            sample_decays[:6], range(6),
            distribution_dir / 'decay_distribution_layers_0_5.png',
            rows=2, columns=3, figsize=(15, 10)
        )
        save_decay_distributions(
            sample_decays[6:], [6],
            distribution_dir / 'decay_distribution_layer_6.png',
            rows=1, columns=1, figsize=(6, 6)
        )

    print(f'Decay visualization saved to {batch_dir}')
    print(f'Decay distributions saved to {variance_dir}')


if __name__ == '__main__':
    main()
