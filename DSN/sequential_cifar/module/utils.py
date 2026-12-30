import time 
import json
from functools import partial
import torch
import torch.cuda.nvtx as nvtx

start_time = None
fwd_counter = 0
bwd_counter = 0
fwd_time_log = [0, 0, 0, 0, 0, 0, 0]
bwd_time_log = [0, 0, 0, 0, 0, 0, 0]
warmup = 100
# warmup = 250
log_epoch = 25

firing_rate_log = [0, 0, 0, 0, 0, 0, 0]
firing_rate_log_epoch = 100

current_neuron_name = ""




def fwd_pre_hook(module, input, hook_name):
    global start_time, fwd_counter, bwd_counter, fwd_time_log, bwd_time_log, warmup, log_epoch, current_neuron_name

    if hook_name != current_neuron_name:
        current_neuron_name = hook_name
        fwd_counter = 0
        bwd_counter = 0
        fwd_time_log = [0, 0, 0, 0, 0, 0, 0]
        bwd_time_log = [0, 0, 0, 0, 0, 0, 0]

    if fwd_counter < 200:
        torch.cuda.synchronize()
        start_time = time.time()



def fwd_post_hook(module, input, output, hook_name):
    global start_time, fwd_counter, fwd_time_log, warmup, log_epoch, firing_rate_log

    if fwd_counter < 200:
        torch.cuda.synchronize()
        period = time.time() - start_time
        

        if fwd_counter >= warmup:
            fwd_time_log[0] = (fwd_time_log[0] * (fwd_counter - warmup) + period) / (fwd_counter - warmup + 1)
        
        fwd_counter += 1
        if fwd_counter >= 200:
            print(f"Forward computation for {hook_name} took {fwd_time_log[0]:.6f} seconds")
    
    
def bwd_pre_hook(module, grad_output, hook_name):
    global start_time, bwd_counter, bwd_time_log, warmup, log_epoch
    
    if bwd_counter < 200:
        torch.cuda.synchronize()
        start_time = time.time()


def bwd_post_hook(module, grad_input, grad_output, hook_name):
    global start_time, bwd_counter, bwd_time_log, warmup, log_epoch
    
    if bwd_counter < 200:
        torch.cuda.synchronize()
        period = time.time() - start_time
        
        if bwd_counter >= warmup:
            bwd_time_log[0] = (bwd_time_log[0] * (bwd_counter - warmup) + period) / (bwd_counter - warmup + 1)
        
        bwd_counter += 1
        if bwd_counter >= 200:
            print(f"Backward computation for {hook_name} took {bwd_time_log[0]:.6f} seconds")
    

def timer(func):
    def wrapper(*args, **kwargs):
        neuron_module = func(*args, **kwargs)
        if kwargs['use_timer']:
            neuron_module.register_forward_pre_hook(partial(fwd_pre_hook, hook_name=kwargs['hook_name']))
            neuron_module.register_forward_hook(partial(fwd_post_hook, hook_name=kwargs['hook_name']))
            neuron_module.register_full_backward_pre_hook(partial(bwd_pre_hook, hook_name=kwargs['hook_name']))
            neuron_module.register_full_backward_hook(partial(bwd_post_hook, hook_name=kwargs['hook_name']))
        return neuron_module
    return wrapper