from module.psn import MaskedSlidingPSN
from module.dsn import DSN
from ops.hgrn.fused_dsn_step import fused_dsn_step
from ops.hgrn.fused_mspsn_step import fused_mspsn_step

from spikingjelly.activation_based import surrogate, neuron

import random
import numpy as np
import torch

import time


np.int = int


class SerialMaskedSlidingPSN(torch.nn.Module):
    def __init__(self, mspsn, B, D):
        super().__init__()
        self.mspsn = mspsn
        self.state = torch.zeros((mspsn.order, B, D), device='cuda')

    @torch.inference_mode()
    def reset(self):
        self.state.zero_()

    def forward(self, x):
        self.state = torch.roll(self.state, shifts=-1, dims=0)
        self.state[-1] = x

        weight = self.mspsn.weight.flatten()
        h = torch.tensordot(weight, self.state, dims=([0], [0]))
        return self.mspsn.surrogate_function(h - self.mspsn.threshold)


class SerialFusedMaskedSlidingPSN(torch.nn.Module):
    def __init__(self, mspsn, B, D):
        super().__init__()
        self.mspsn = mspsn
        self.state = torch.zeros((mspsn.order, B, D), device='cuda')
        self.output = torch.zeros((B, D), device='cuda')
        self.position = 0

    @torch.inference_mode()
    def reset(self):
        self.state.zero_()
        self.position = 0

    def forward(self, x):
        output = fused_mspsn_step(
            x,
            self.state,
            self.mspsn.weight,
            self.mspsn.threshold,
            self.output,
            self.position
        )
        self.position = (self.position + 1) % self.mspsn.order
        return output


class SerialFusedDSN(torch.nn.Module):
    def __init__(self, dsn, B, D):
        super().__init__()
        self.dsn = dsn
        self.conv_state = torch.zeros(
            (B, D, dsn.alpha_proj.d_conv), device='cuda'
        )
        self.u_mem = torch.zeros((B, D), device='cuda')
        self.output = torch.zeros((B, D), device='cuda')

    @torch.inference_mode()
    def reset(self):
        self.conv_state.zero_()
        self.u_mem.zero_()

    def forward(self, x):
        return fused_dsn_step(
            x,
            self.conv_state,
            self.dsn.alpha_proj.conv1d.weight,
            self.dsn.alpha_proj.conv1d.bias,
            self.u_mem,
            self.output
        )


def run_lif(T, B, D):
    x = torch.randn((T, B, D), device='cuda')

    with torch.inference_mode():
        for t in range(100):
            lif_neuron(x[t])

        lif_neuron.reset()
        torch.cuda.synchronize()
        start = time.time()

        for t in range(T):
            lif_neuron(x[t])

        torch.cuda.synchronize()
        total_time = time.time() - start

    lif_neuron.reset()
    print(f"LIF total time for {T} steps: {total_time} seconds.")
    print(f"LIF average time per step: {total_time / T * 1000} ms.")


def run_mspsn(T, B, D):
    x = torch.randn((T, B, D), device='cuda')

    with torch.inference_mode():
        for t in range(100):
            mspsn_neuron(x[t])

        mspsn_neuron.reset()
        torch.cuda.synchronize()
        start = time.time()

        for t in range(T):
            mspsn_neuron(x[t])

        torch.cuda.synchronize()
        total_time = time.time() - start

    mspsn_neuron.reset()
    print(f"Sliding PSN total time for {T} steps: {total_time} seconds.")
    print(f"Sliding PSN average time per step: {total_time / T * 1000} ms.")


def run_fused_mspsn(T, B, D):
    x = torch.randn((T, B, D), device='cuda')

    with torch.inference_mode():
        for t in range(100):
            fused_mspsn_neuron(x[t])

        fused_mspsn_neuron.reset()
        torch.cuda.synchronize()
        start = time.time()

        for t in range(T):
            fused_mspsn_neuron(x[t])

        torch.cuda.synchronize()
        total_time = time.time() - start

    fused_mspsn_neuron.reset()
    print(f"Fused Sliding PSN total time for {T} steps: {total_time} seconds.")
    print(f"Fused Sliding PSN average time per step: {total_time / T * 1000} ms.")


def run_dsn(T, B, D):
    x = torch.randn((T, B, D), device='cuda')

    with torch.inference_mode():
        for t in range(100):
            dsn_neuron(x[t].unsqueeze(1))

        dsn_neuron.clear_cache()
        torch.cuda.synchronize()
        start = time.time()

        for t in range(T):
            dsn_neuron(x[t].unsqueeze(1))

        torch.cuda.synchronize()
        total_time = time.time() - start

    dsn_neuron.clear_cache()
    print(f"DSN total time for {T} steps: {total_time} seconds.")
    print(f"DSN average time per step: {total_time / T * 1000} ms.")


def run_fused_dsn(T, B, D):
    x = torch.randn((T, B, D), device='cuda')

    with torch.inference_mode():
        for t in range(100):
            fused_dsn_neuron(x[t])

        fused_dsn_neuron.reset()
        torch.cuda.synchronize()
        start = time.time()

        for t in range(T):
            fused_dsn_neuron(x[t])

        torch.cuda.synchronize()
        total_time = time.time() - start

    fused_dsn_neuron.reset()
    print(f"Fused DSN total time for {T} steps: {total_time} seconds.")
    print(f"Fused DSN average time per step: {total_time / T * 1000} ms.")


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    B, T, D = 1, 2048, 512

    lif_neuron = neuron.LIFNode(
        tau=2.,
        detach_reset=True,
        surrogate_function=surrogate.ATan(),
        v_reset=None,
        step_mode='s',
        backend='torch'
    ).to('cuda').eval()

    mspsn = MaskedSlidingPSN(
        order=4,
        surrogate_function=surrogate.ATan(),
        exp_init=False,
        backend='conv'
    ).to('cuda').eval()
    mspsn_neuron = SerialMaskedSlidingPSN(mspsn, B, D).eval()
    fused_mspsn_neuron = SerialFusedMaskedSlidingPSN(mspsn, B, D).eval()

    dsn_neuron = DSN(parallel_only=False, channels=D).to('cuda').eval()
    fused_dsn_neuron = SerialFusedDSN(dsn_neuron, B, D).eval()

    run_lif(T, B, D)
    run_mspsn(T, B, D)
    run_fused_mspsn(T, B, D)
    run_dsn(T, B, D)
    run_fused_dsn(T, B, D)
