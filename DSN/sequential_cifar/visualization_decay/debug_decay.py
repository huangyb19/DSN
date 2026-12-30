#!/usr/bin/env python3
"""Plot the step-by-step DSN membrane-potential update for selected channels.

The values stored in ``decay.csv`` are already ``exp(alpha)`` from the model.
They are therefore used directly as the alpha in

    u[t] = alpha[t] * u[t - 1] + (1 - alpha[t]) * x[t].

No logarithm or exponential transformation is applied in this script.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = (
    SCRIPT_DIR
    / "visualization_decay"
    / "outputs_20260806-234538"
    / "checkpoint_max"
    / "batch_0"
    / "sample_0"
    / "layer_4"
)


def load_csv(input_dir: Path, name: str) -> np.ndarray:
    path = input_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")
    return np.atleast_2d(np.loadtxt(path, delimiter=","))


def calculate_membrane(x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Evaluate the DSN recurrence with an initial membrane potential of zero."""
    u = np.empty_like(x, dtype=np.float64)
    previous_u = 0.0
    for index, (x_t, alpha_t) in enumerate(zip(x, alpha)):
        previous_u = alpha_t * previous_u + (1.0 - alpha_t) * x_t
        u[index] = previous_u
    return u


def build_piecewise_trajectory(
    alpha: np.ndarray, u: np.ndarray, decay_offset: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split each update into decay and input events for visualization.

    At integer time t, the input contribution causes a vertical jump to u[t].
    At t + decay_offset, the state is multiplied by alpha[t + 1].  It then
    remains at that value until the next input arrives.  The resulting value at
    the next integer time is exactly the DSN recurrence above.
    """
    step_count = len(u)
    trajectory_t = [0.0, 1.0, 1.0]
    trajectory_u = [0.0, 0.0, u[0]]
    for index in range(step_count - 1):
        time = float(index + 1)
        next_pre_input_u = alpha[index + 1] * u[index]
        trajectory_t.extend(
            [time + decay_offset, time + 1.0, time + 1.0]
        )
        trajectory_u.extend([next_pre_input_u, next_pre_input_u, u[index + 1]])

    return np.asarray(trajectory_t), np.asarray(trajectory_u)


def save_channel_plot(
    x: np.ndarray,
    alpha: np.ndarray,
    spikes: np.ndarray,
    channel: int,
    output_dir: Path,
    decay_offset: float,
    dpi: int,
) -> None:
    u = calculate_membrane(x, alpha)
    line_t, line_u = build_piecewise_trajectory(alpha, u, decay_offset)
    integer_t = np.arange(1, len(x) + 1)
    fired = spikes > 0

    fig, (potential_ax, spike_ax) = plt.subplots(
        2,
        1,
        figsize=(14, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": (3, 1), "hspace": 0.08},
        constrained_layout=True,
    )

    potential_ax.plot(
        line_t,
        line_u,
        color="#1769aa",
        linewidth=1.8,
        label="Membrane-potential trajectory",
        zorder=2,
    )
    potential_ax.scatter(
        integer_t[fired],
        u[fired],
        s=35,
        color="#b71c1c",
        label="Spike emission",
        zorder=4,
    )
    potential_ax.axhline(
        0.0,
        color="black",
        linestyle="-",
        linewidth=0.8,
        zorder=1,
    )
    potential_ax.axhline(
        0.5,
        color="0.55",
        linestyle="--",
        linewidth=0.7,
        label="Threshold",
        zorder=1,
    )
    potential_ax.set_ylabel("Membrane potential", fontsize=17)
    potential_ax.set_title(
        f"DSN membrane potential and spikes, channel {channel}",
        fontsize=20,
    )
    potential_ax.tick_params(axis="both", labelsize=15)
    potential_ax.legend(loc="best", fontsize=15, frameon=True)
    potential_ax.set_ylim(-2.0, 4.5)
    potential_ax.margins(x=0.01)

    spike_ax.vlines(
        integer_t[fired],
        0.0,
        spikes[fired],
        color="#8b0000",
        linewidth=2.0,
    )
    spike_ax.axhline(0.0, color="0.2", linewidth=0.8)
    spike_ax.set_ylabel("Spike", fontsize=17)
    spike_ax.set_xlabel("Time step", fontsize=17)
    spike_ax.tick_params(axis="both", labelsize=15)

    spike_max = max(1, int(np.ceil(np.max(spikes))))
    spike_ax.set_ylim(0.0, spike_max + 0.45)
    spike_ax.set_yticks(np.arange(0, spike_max + 1))
    spike_ax.set_xlim(0.5, len(x) + 0.5)
    tick_interval = 1 if len(x) <= 16 else 2
    spike_ax.set_xticks(np.arange(1, len(x) + 1, tick_interval))
    fig.align_ylabels((potential_ax, spike_ax))

    output_stem = output_dir / f"debug_decay_channel_{channel}"
    fig.savefig(output_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(f"channel {channel}: {output_stem.with_suffix('.png')}")
    print(f"channel {channel}: {output_stem.with_suffix('.svg')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot DSN membrane potentials and spike trains from saved CSV files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing x.csv, decay.csv, and s.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to --input-dir.",
    )
    parser.add_argument("--channels", type=int, nargs="+", default=[7, 19])
    parser.add_argument(
        "--decay-offset",
        type=float,
        default=0.25,
        help="Fractional time used to display the decay/reset event.",
    )
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.decay_offset < 1.0:
        raise ValueError("--decay-offset must be strictly between 0 and 1")

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    x = load_csv(input_dir, "x.csv")
    alpha = load_csv(input_dir, "decay.csv")
    spikes = load_csv(input_dir, "s.csv")
    if x.shape != alpha.shape or x.shape != spikes.shape:
        raise ValueError(
            f"CSV shapes must match, got x={x.shape}, alpha={alpha.shape}, "
            f"s={spikes.shape}"
        )

    channel_count = x.shape[1]
    for channel in args.channels:
        if not 0 <= channel < channel_count:
            raise IndexError(
                f"Channel {channel} is out of range for {channel_count} channels"
            )
        save_channel_plot(
            x=x[:, channel],
            alpha=alpha[:, channel],
            spikes=spikes[:, channel],
            channel=channel,
            output_dir=output_dir,
            decay_offset=args.decay_offset,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
