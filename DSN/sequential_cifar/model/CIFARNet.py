import torch
import torch.nn as nn

from spikingjelly.activation_based import functional, surrogate, layer

from module.registry import create_neuron


class CIFARNet(nn.Module):
    CONV_BLOCK = 2
    CONV_SUB_BLOCK = 3

    def __init__(self, channels, neuron_name: str, class_num: int, T: int, dim: int=32, use_timer: bool=False):
        super().__init__()
        self.T = T
        neuron_module = create_neuron(neuron_name)
        conv = []
        
        for i in range(self.__class__.CONV_BLOCK):
            for j in range(self.__class__.CONV_SUB_BLOCK):
                if conv.__len__() == 0:
                    in_channels = 3
                else:
                    in_channels = channels
                conv.append(layer.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False))
                conv.append(layer.BatchNorm2d(channels))
                conv.append(neuron_module(T=T, features=channels, dim=(dim // (i + 1)) * (dim // (i + 1)),
                                          surrogate_function=surrogate.ATan(),
                                          use_timer=use_timer, hook_name=f'{self.__class__.__name__}_{neuron_name}_{3 * i + j}'))

            conv.append(layer.AvgPool2d(2, 2))

        self.conv = nn.Sequential(*conv)

        self.fc = nn.Sequential(
            layer.Flatten(),
            layer.Linear(channels * 8 * 8, channels * 8 * 8 // 4),
            neuron_module(T=T, features=channels * 8 * 8 // 4, dim=1,
                          surrogate_function=surrogate.ATan(),
                          use_timer=use_timer, hook_name=f'{self.__class__.__name__}_{neuron_name}_{self.__class__.CONV_BLOCK * self.__class__.CONV_SUB_BLOCK}'),
            layer.Linear(channels * 8 * 8 // 4, class_num),
        )

        functional.set_step_mode(self, 'm')

    def forward(self, x: torch.Tensor):
        # [T, B, C, H, W]
        x = x.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)
        return self.fc(self.conv(x)).mean(0)