import re
import torch.nn as nn

from spikingjelly.activation_based import neuron

from .glif import FunctionalLayer, LIFSpike_CW, get_initial_dict
from .psn import LIFNoReset, PSN, PorderMaskedPSN, MaskedSlidingPSN, LIFQtrick, PSNReset, PLIFQtrick, PLIFNoReset, MaskedSlidingPSNReset
from .dsn import DSNforSCifar, DSNforCifar
from .gru import ChannelWiseGRU

from .utils import timer

NEURON_REGISTRY = {}


def register_module(name):
    def decorator(func):
        NEURON_REGISTRY[name] = func
        return func
    return decorator


def create_neuron(name):
    if name not in NEURON_REGISTRY:
        raise ValueError(f"Function {name} is not registered!")
    return NEURON_REGISTRY[name]


@register_module('relu')
@timer
def neuron_relu():
    return nn.ReLU()


@register_module('gru')
@timer
def neuron_gru(**kwargs):
    return ChannelWiseGRU(features=kwargs['features'])


@register_module('lif')
@timer
def neuron_lif(**kwargs):
    return neuron.LIFNode(tau=2., detach_reset=True, surrogate_function=kwargs['surrogate_function'], v_reset=None, step_mode='m', backend='cupy')

@register_module('lifnr')
@timer
def neuron_lifnr(**kwargs):
    return LIFNoReset(tau=2., surrogate_function=kwargs['surrogate_function'])


@register_module('plif')
@timer
def neuron_plif(**kwargs):
    return neuron.ParametricLIFNode(init_tau=2., detach_reset=True, 
                                    surrogate_function=kwargs['surrogate_function'], v_reset=None, step_mode='m', backend='cupy')
    


@register_module('plif_torch')
@timer
def neuron_plif_torch(**kwargs):
    return neuron.ParametricLIFNode(init_tau=2., detach_reset=True, 
                                    surrogate_function=kwargs['surrogate_function'], v_reset=None, step_mode='m', backend='torch')


@register_module('klif')
@timer
def neuron_klif(**kwargs):
    # if detach reset, the KLIF will not converge
    return neuron.KLIFNode(surrogate_function=kwargs['surrogate_function'], v_reset=None, step_mode='m')


@register_module('glif')
@timer
def neuron_glif(**kwargs):
    if 'channels' in kwargs.keys():
            return nn.Sequential(
                FunctionalLayer(f=lambda x: x.unsqueeze(-1)),
                LIFSpike_CW(kwargs['channels'], **get_initial_dict(kwargs['T'])),
                FunctionalLayer(f=lambda x: x.squeeze(-1)),
            )
    elif 'features' in kwargs.keys():
        return nn.Sequential(
            FunctionalLayer(f=lambda x: x.unsqueeze(-1).unsqueeze(-1)),
            LIFSpike_CW(kwargs['features'], **get_initial_dict(kwargs['T'])),
            FunctionalLayer(f=lambda x: x.squeeze(-1).squeeze(-1)),
        )
    else:
        raise NotImplementedError


@register_module('psn')
@timer
def neuron_psn(**kwargs):
    return PSN(T=kwargs['T'], surrogate_function=kwargs['surrogate_function'])


@register_module('mpsn')
@timer
def neuron_mpsn(**kwargs):
    return PorderMaskedPSN(T=kwargs['T'], surrogate_function=kwargs['surrogate_function'], P=kwargs['P'])


@register_module('mspsn')
@timer
def neuron_mspsn(**kwargs):
    return MaskedSlidingPSN(order=kwargs['P'], surrogate_function=kwargs['surrogate_function'], exp_init=kwargs['exp_init'], backend='gemm')


@register_module('dsn')
@timer
def neuron_dsn(**kwargs):
    if re.match(re.compile(r'SCIFARNet'), kwargs['hook_name']):
        return DSNforSCifar(parallel_only=True, channels=kwargs['features'], expand_dim=kwargs['dim'])
    elif re.match(re.compile(r'CIFARNet'), kwargs['hook_name']):
        return DSNforCifar(parallel_only=True, channels=kwargs['features'], expand_dim=kwargs['dim'])
    else:
        return None
