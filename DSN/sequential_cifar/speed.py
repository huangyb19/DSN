from ops.hgrn import chunk_hgrn
from ops.hgrn import fused_recurrent_hgrn

from module.psn import PSN, MaskedSlidingPSN
from module.dsn import DSN
from module.utils import timer

from spikingjelly.activation_based import surrogate, neuron

import random
import numpy as np
import torch
import torch.nn.functional as F

import time

np.int = int

@timer
def func_lif(**kwargs):
    return neuron.LIFNode(tau=2., detach_reset=True, surrogate_function=surrogate.ATan(), v_reset=None, step_mode='m', backend='cupy').to('cuda')

@timer
def func_psn(**kwargs):
    return PSN(T=kwargs['T'], surrogate_function=surrogate.ATan()).to('cuda')

@timer
def func_mspsn(**kwargs):
    return MaskedSlidingPSN(order=kwargs['T'], surrogate_function=surrogate.ATan(), exp_init=False, backend='conv').to('cuda')

@timer
def func_dsn(**kwargs):
    return DSN(parallel_only=True, channels=kwargs['D']).to('cuda')


def run_lif(T, B, D):
    for i in range(200):

        if i == 100:
            torch.cuda.synchronize()
            start = time.time()

        x = torch.randn((T, B, D), device='cuda').requires_grad_(True)

        o = lif_neuron(x)

        o = o.mean()
        o.backward()

        lif_neuron.reset()
    
    torch.cuda.synchronize()
    print(f"LIF total time for 100 runs: {time.time() - start} seconds.")



def run_psn(T, B, D):
    for i in range(200):

        if i == 100:
            torch.cuda.synchronize()
            start = time.time()

        x = torch.randn((T, B, D), device='cuda').requires_grad_(True)

        o = psn_neuron(x)

        o = o.mean()
        o.backward()
    
    torch.cuda.synchronize()
    print(f"PSN total time for 100 runs: {time.time() - start} seconds.")


def run_mspsn(T, B, D):
    for i in range(200):

        if i == 100:
            torch.cuda.synchronize()
            start = time.time()

        x = torch.randn((T, B, D), device='cuda').requires_grad_(True)

        o = mspsn_neuron(x)

        o = o.mean()
        o.backward()
    
    torch.cuda.synchronize()
    print(f"Sliding PSN total time for 100 runs: {time.time() - start} seconds.")


def run_dsn(T, B, D):
    for i in range(200):

        if i == 100:
            torch.cuda.synchronize()
            start = time.time()

        x = torch.randn((B, T, D), device='cuda').requires_grad_(True)

        o = dsn_neuron(x)

        o = o.mean()
        o.backward()

        dsn_neuron.clear_cache()
    
    torch.cuda.synchronize()
    print(f"DSN total time for 100 runs: {time.time() - start} seconds.")





if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    B, T, D = 16, 16384, 512
    
    # PSN
    # lif_neuron = neuron.LIFNode(tau=2., detach_reset=True, surrogate_function=surrogate.ATan(), v_reset=None, step_mode='m', backend='cupy')
    # psn_neuron = PSN(T=T, surrogate_function=surrogate.ATan()).to('cuda')
    # mspsn_neuron = MaskedSlidingPSN(order=16, surrogate_function=surrogate.ATan(), exp_init=False, backend='conv').to('cuda')
    # dsn_neuron = DSN(parallel_only=True, channels=D).to('cuda')

    psn_neuron = func_psn(T=T, use_timer=True, hook_name='psn')
    mspsn_neuron = func_mspsn(T=64, use_timer=True, hook_name='mspsn')
    dsn_neuron = func_dsn(D=D, use_timer=True, hook_name='dsn')

    # run_psn(T, B, D)
    run_mspsn(T, B, D)
    run_dsn(T, B, D)