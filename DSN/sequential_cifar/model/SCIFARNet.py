import torch
import torch.nn as nn

from spikingjelly.activation_based import functional, surrogate, layer

from module.registry import create_neuron



class SCIFARNet(nn.Module):
    def __init__(self, channels, neuron_name: str, class_num: int, T: int=32, dim: int=32, P: int=-1, exp_init: bool=False, use_timer: bool=False):
        super().__init__()
        neuron_module = create_neuron(neuron_name)
        conv = []
        for i in range(2):
            for j in range(3):
                if conv.__len__() == 0:
                    in_channels = 3
                else:
                    in_channels = channels
                conv.append(layer.Conv1d(in_channels, channels, kernel_size=3, padding=1, bias=False))
                conv.append(layer.BatchNorm1d(channels))
                conv.append(neuron_module(T=T, features=channels, dim=dim // (i + 1), 
                                         surrogate_function=surrogate.ATan(), channels=channels, P=P, exp_init=exp_init,
                                         use_timer=use_timer, hook_name=f'{self.__class__.__name__}_{neuron_name}_{3 * i + j}'))

            conv.append(layer.AvgPool1d(2))

        self.conv = nn.Sequential(*conv)

        self.fc = nn.Sequential(
            layer.Flatten(),
            layer.Linear(channels * 8, channels * 8 // 4),
            neuron_module(T=T, features=channels * 8 // 4, dim=1, 
                          surrogate_function=surrogate.ATan(), P=P, exp_init=exp_init,
                          use_timer=use_timer, hook_name=f'{self.__class__.__name__}_{neuron_name}_6'),
            layer.Linear(channels * 8 // 4, class_num),
        )

        functional.set_step_mode(self, 'm')

    def forward(self, x_seq: torch.Tensor):
        # input: [N, C, H, W] -> [W, N, C, H] = [32, N, 3, 32]
        x_seq = x_seq.permute(3, 0, 1, 2)
        x_seq = self.fc(self.conv(x_seq))  # [W, N, C]
        return x_seq.mean(0)