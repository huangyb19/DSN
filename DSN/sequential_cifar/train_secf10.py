import os

import torch
import torch.nn.functional as F

import random
import numpy as np

np.int = int

from spikingjelly.activation_based import functional
import wandb

import time
import argparse
import logging
from torch.cuda import amp

import datetime
import sys

from dataset.dataset_cifar import get_train_dataloader, get_test_dataloader
from model import CIFARNet, GRUNet, S4DNet, SCIFARNet


def set_seed_cpu(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def set_seed_cuda(seed):
    torch.cuda.manual_seed_all(seed)


def main():
    
    parser = argparse.ArgumentParser(description='Classify Sequential CIFAR10/100')
    parser.add_argument('-device', default='cuda:0', help='device')
    parser.add_argument('-batch-size', default=128, type=int, help='batch size')
    parser.add_argument('-epochs', default=64, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-j', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 0)')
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
    parser.add_argument('-seed', type=int, default=42)
    parser.add_argument('-use_wandb', action='store_true', help='use wandb to log information')
    parser.add_argument('-net', type=str, default='scifar', help='net to use')
    parser.add_argument('-use_timer', action='store_true', help='use timer for neuron')
    parser.add_argument('-T', type=int, default=None, help='timestep')
    parser.add_argument('-s4d-state', type=int, default=64, help='S4D state dimension')
    parser.add_argument('-s4d-layers', type=int, default=4, help='number of S4D residual blocks')
    parser.add_argument('-s4d-dropout', type=float, default=0.1, help='S4D dropout probability')
    parser.add_argument('-gru-layers', type=int, default=5, help='number of stacked GRU layers')
    parser.add_argument('-gru-dropout', type=float, default=0.1, help='dropout between GRU layers')

    args = parser.parse_args()
    
    set_seed_cpu(args.seed)

    if args.use_wandb:
        with open('wandb_key.txt', 'r', encoding='utf-8') as f:
            key = f.readline()
        wandb.login(key=key)

    train_data_loader = get_train_dataloader(args)
    test_data_loader = get_test_dataloader(args)

    # put cuda setting after getting dataloader to avoid segmentation error in triton launch
    torch.cuda.set_device(args.device)
    set_seed_cuda(args.seed)
    
    model_name = args.net if args.net in ('s4d', 'gru') else args.neu
    out_dir = f'{model_name}_class{args.class_num}_e{args.epochs}_b{args.batch_size}_{args.opt}_lr{args.lr}_c{args.channels}'
    if args.net == 's4d':
        out_dir += f'_n{args.s4d_state}_l{args.s4d_layers}_d{args.s4d_dropout}'
    elif args.net == 'gru':
        out_dir += f'_l{args.gru_layers}_d{args.gru_dropout}'
    if args.amp:
        out_dir += '_amp'

    if args.P is not None:
        out_dir += f'_P{args.P}'
        if args.exp_init:
            out_dir += '_ei'

    date = (datetime.datetime.now()).strftime("%Y-%m-%d-%H-%M-%S")
    pt_dir = os.path.join('checkpoints', out_dir, date)
    if not os.path.exists(pt_dir):
        os.makedirs(pt_dir)
    print(f'Checkpoint directory: {os.path.abspath(pt_dir)}', flush=True)
    logging.basicConfig(filename=os.path.join(pt_dir, 'train.log'), level=logging.INFO)
    logging.info(f'Device: {args.device} ({torch.cuda.get_device_name(args.device)})')
    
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

    params_num = sum([param.nelement() for param in net.parameters()])
    logging.info(f"Number of parameters of model: {params_num}")
    if args.use_wandb:
        wandb_dict = vars(args)
        wandb_dict['params_num'] = params_num
        wandb.init(
            project=f"sequential-cifar{args.class_num}-ACP-A100",
            name=os.path.join(out_dir, date),
            config=wandb_dict
        )

    scaler = None
    if args.amp:
        scaler = amp.GradScaler()

    start_epoch = 0
    max_test_acc = -1

    optimizer = None
    if args.opt == 'sgd':
        optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum)
    elif args.opt == 'adamw':
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.)
    else:
        raise NotImplementedError(args.opt)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        net.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        max_test_acc = checkpoint['max_test_acc']
        logging.info(max_test_acc)
    
    logging.info(f'Start time: {(datetime.datetime.now()).strftime("%Y-%m-%d %H:%M:%S")}')

    checkpoint = {
        'net': net.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
        'epoch': 0,
        'max_test_acc': 0.0
    }

    torch.save(checkpoint, os.path.join(pt_dir, 'checkpoint_init.pth'))

    for epoch in range(start_epoch, args.epochs):
        if args.neu == 'mpsn':
            for module in net.modules():
                if hasattr(module, 'update_k'):
                    module.update_k(epoch, args.epochs)

        start_time = time.time()
        net.train()
        train_loss = 0
        train_acc = 0
        train_samples = 0

        for batch_index, (img, label) in enumerate(train_data_loader):
            # print(f"batch {batch_index} / {len(train_data_loader)}")
            optimizer.zero_grad()
            img = img.to(args.device, non_blocking=True)
            label = label.to(args.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                y = net(img)
                # print(y.dtype)
                loss = F.cross_entropy(y, label, label_smoothing=0.1)
            # sys.exit(0)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_samples += label.shape[0]
            train_loss += loss.item() * label.shape[0]
            train_acc += (y.argmax(1) == label.argmax(1)).float().sum().item()

            functional.reset_net(net)

        train_time = time.time()
        train_speed = train_samples / (train_time - start_time)
        train_loss /= train_samples
        train_acc /= train_samples

        if args.use_wandb:
            wandb.log({"train_loss": train_loss, "train_acc": train_acc}, step=epoch)
        lr_scheduler.step()

        net.eval()
        test_loss = 0
        test_acc = 0
        test_samples = 0
        with torch.no_grad():
            for img, label in test_data_loader:
                img = img.to(args.device)
                label = label.to(args.device)
                y = net(img)
                loss = F.cross_entropy(y, label)
                test_samples += label.numel()
                test_loss += loss.item() * label.numel()
                test_acc += (y.argmax(1) == label).float().sum().item()
                functional.reset_net(net)
        test_time = time.time()
        test_speed = test_samples / (test_time - train_time)
        test_loss /= test_samples
        test_acc /= test_samples
        
        save_max = False
        if test_acc > max_test_acc:
            max_test_acc = test_acc
            save_max = True
        
        if args.use_wandb:
            wandb.log({"test_loss": test_loss, "test_acc": test_acc, "max_test_acc": max_test_acc}, step=epoch)

        checkpoint = {
            'net': net.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'epoch': epoch,
            'max_test_acc': max_test_acc
        }

        if save_max:
            torch.save(checkpoint, os.path.join(pt_dir, 'checkpoint_max.pth'))

        torch.save(checkpoint, os.path.join(pt_dir, 'checkpoint_latest.pth'))

        logging.info(args)
        # print(out_dir)
        logging.info(f'epoch = {epoch}, train_loss ={train_loss: .4f}, train_acc ={train_acc: .4f}, test_loss ={test_loss: .4f}, test_acc ={test_acc: .4f}, max_test_acc ={max_test_acc: .4f}')
        logging.info(f'train speed ={train_speed: .4f} images/s, test speed ={test_speed: .4f} images/s')
        logging.info(f'escape time = {(datetime.datetime.now() + datetime.timedelta(seconds=(time.time() - start_time) * (args.epochs - epoch))).strftime("%Y-%m-%d %H:%M:%S")}\n')
    
    if args.use_wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
