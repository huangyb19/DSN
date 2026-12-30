import torch
import torch.nn.functional as F
from torch.cuda import amp

import random
import numpy as np
import argparse

from spikingjelly.activation_based import functional

from dataset.dataset_cifar import get_test_dataloader
from model import CIFARNet, GRUNet, S4DNet, SCIFARNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    
    parser = argparse.ArgumentParser(description='Classify Sequential CIFAR10/100')
    parser.add_argument('-device', default='cuda:0', help='device')
    parser.add_argument('-batch-size', default=128, type=int, help='batch size')
    parser.add_argument('-epochs', default=64, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-j', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('-data-dir', type=str, help='root dir of CIFAR10/100 dataset')
    parser.add_argument('-out-dir', type=str, default='./logs', help='root dir for saving logs and checkpoint')
    parser.add_argument('-resume', type=str, help='resume from the checkpoint path')
    parser.add_argument('-amp', action='store_true', help='automatic mixed precision training')
    parser.add_argument('-opt', type=str, help='use which optimizer. SDG or Adam')
    parser.add_argument('-momentum', default=0.9, type=float, help='momentum for SGD')
    parser.add_argument('-lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('-channels', default=128, type=int, help='channels of CSNN')
    parser.add_argument('-neu', type=str, help='use which neuron')
    parser.add_argument('-class-num', type=int, default=10)

    parser.add_argument('-P', type=int, default=None, help='the order of the masked/sliding PSN')
    parser.add_argument('-exp-init', action='store_true', help='use the exp init method to initialize the weight of SPSN')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('-net', type=str, default='scifar', help='net to use')
    parser.add_argument('-use_timer', action='store_true', help='use timer for neuron')
    parser.add_argument('-T', type=int, default=None, help='timestep')
    parser.add_argument('-s4d-state', type=int, default=64, help='S4D state dimension')
    parser.add_argument('-s4d-layers', type=int, default=4, help='number of S4D residual blocks')
    parser.add_argument('-s4d-dropout', type=float, default=0.1, help='S4D dropout probability')
    parser.add_argument('-gru-layers', type=int, default=5, help='number of stacked GRU layers')
    parser.add_argument('-gru-dropout', type=float, default=0.1, help='dropout between GRU layers')

    args = parser.parse_args()
    
    torch.cuda.set_device(args.device)
    set_seed(args.seed)

    test_data_loader = get_test_dataloader(args)
    
    if args.net == 'scifar':
        net = SCIFARNet(channels=args.channels, neuron_name=args.neu, class_num=args.class_num, P=args.P, exp_init=args.exp_init, use_timer=args.use_timer)
    elif args.net == 'cifar':
        net = CIFARNet(channels=args.channels, neuron_name=args.neu, T=args.T, class_num=args.class_num, use_timer=args.use_timer)
    elif args.net == 's4d':
        net = S4DNet(
            channels=args.channels,
            class_num=args.class_num,
            d_state=args.s4d_state,
            n_layers=args.s4d_layers,
            dropout=args.s4d_dropout,
        )
    elif args.net == 'gru':
        net = GRUNet(
            channels=args.channels,
            class_num=args.class_num,
            n_layers=args.gru_layers,
            dropout=args.gru_dropout,
        )
    else:
        raise ValueError(f'unknown network: {args.net}')
    net.to(args.device)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device)
        net.load_state_dict(checkpoint['net'])
    
    scaler = None
    if args.amp:
        scaler = amp.GradScaler()

    net.eval()
    test_loss = 0
    test_acc = 0
    test_samples = 0
    with torch.no_grad():
        for img, label in test_data_loader:
            img = img.to(args.device)
            label = label.to(args.device)
            with torch.cuda.amp.autocast(enabled=scaler is not None):
                y = net(img)
                loss = F.cross_entropy(y, label)

            test_samples += label.numel()
            test_loss += loss.item() * label.numel()
            test_acc += (y.argmax(1) == label).float().sum().item()
            functional.reset_net(net)

            # this break is for profiling
            # break
    # print(3/0)
    test_loss /= test_samples
    test_acc /= test_samples

    print(args)
    print(f'test_loss ={test_loss: .4f}, test_acc ={test_acc: .4f}')


if __name__ == '__main__':
    main()
