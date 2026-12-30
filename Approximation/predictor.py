import os
import json
import torch
import torch.optim as optim
import argparse
import random
import numpy as np
import re
import yaml
import logging
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from model import DynamicPSNPredictor


parser = argparse.ArgumentParser(description='Demo of argparse')
parser.add_argument('--device', default='cuda:0')
parser.add_argument('--data_dir', type=str, default=None)
parser.add_argument('--train_log_path', type=str, default=None)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--load_checkpoint_file', type=str, default=None)
parser.add_argument('--save_checkpoint_dir', type=str, default=None)


def logger_setup(filename):
    logger = logging.getLogger(__name__)
    stream_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(filename=filename)

    logger.setLevel(logging.DEBUG)
    stream_handler.setLevel(logging.INFO)
    file_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter("[%(asctime)s] [%(filename)s] [line:%(lineno)d] [%(levelname)s] %(message)s")
    stream_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    return logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    

class BasicDataset(Dataset):
    def __init__(self, data_dir, train=True):
        self.data_dir = data_dir
        self.data_filename = 'train.npy' if train else 'test.npy'
        self.data_x = np.load(os.path.join(self.data_dir, 'x_' + self.data_filename))
        self.data_h = np.load(os.path.join(self.data_dir, 'h_' + self.data_filename))
        self.data_s = np.load(os.path.join(self.data_dir, 's_' + self.data_filename))

    def __len__(self):
        return len(self.data_x)

    def __getitem__(self, idx):
        x = torch.Tensor(self.data_x[idx])
        h = torch.Tensor(self.data_h[idx])
        s = torch.Tensor(self.data_s[idx])
        return x, h, s
    
    def firepoint_per_channel(self):
        return self.data_x.size / self.data_x.shape[-1]
    
    def numel(self):
        return self.data_x.size
    
    def channels(self):
        return self.data_x.shape[-1]


def get_model(args):
    if args.load_checkpoint_file:
        model = torch.load(args.load_checkpoint_file)
        logger.info(f"Load model from {args.load_checkpoint_file}")
        # match = re.search(r'\d+', args.load_checkpoint_file)
        return model
    else:
        with open(os.path.join(args.data_dir, f"config.yml"), 'r', encoding='utf-8') as file:
            config = yaml.load(file, Loader=yaml.FullLoader)
        beta_list = []
        for node_param in config['nodes']:
            beta_list.append(1 / node_param['tau'])
        beta_list = torch.Tensor(beta_list)
        model = DynamicPSNPredictor(config['timestep'], len(config['nodes']), 'causal_conv', beta_list)
        return model


def train(model, dataloader: DataLoader, optimizer: optim.Adam):
    model.train()
    correct_point = 0

    dataloader_tqdm = tqdm(dataloader, total=len(dataloader), leave=False)
    for x, h, s in dataloader_tqdm:
        x, h, s = x.to(args.device), h.to(args.device), s.to(args.device)
        optimizer.zero_grad()

        h_pred = model(x)

        loss = F.mse_loss(h_pred, h)

        # s_pred = (h_pred >= 1.0)
        s_pred = torch.round(torch.clamp(h_pred, min=0, max=4))

        # match_map = (s_pred == s)
        match_map = 4 - torch.abs(s_pred - s)
        correct_point += match_map.sum().item()
        
        loss.backward()
        optimizer.step()

        dataloader_tqdm.set_description(f'Epoch [{epoch}/{args.epochs}]')
        dataloader_tqdm.set_postfix(loss = loss.item())
    
    # acc = correct_point / dataloader.dataset.numel()
    acc = correct_point / (4 * dataloader.dataset.numel())
    return acc


def valid(model, dataloader: DataLoader, is_plot: bool):
    model.eval()
    correct_point_all = []
    gt_label_all = []
    pred_label_all = []
    count = 0

    with torch.no_grad():
        dataloader_tqdm = tqdm(dataloader, total=len(dataloader), leave=False)
        for x, h, s in dataloader_tqdm:
            x, h, s = x.to(args.device), h.to(args.device), s.to(args.device)
            h_pred = model(x)

            # s_pred = h_pred >= 1.0
            s_pred = torch.round(torch.clamp(h_pred, min=0, max=4))

            # match_map = (s_pred == s)
            match_map = 4 - torch.abs(s_pred - s)

            if is_plot:
                plt_step=128
                for i in range(len(x)):
                    if count in [1, 36, 53, 66]:
                        plot(h_pred, h, s_pred, s, sample=i, count=count, plt_step=plt_step)
                    count += 1
                
            correct_point = match_map.sum(dim=(0, 1)).tolist()
            gt_label = s.reshape(s.shape[0] * s.shape[1], s.shape[2]).T.tolist()
            pred_label = s_pred.reshape(s.shape[0] * s.shape[1], s.shape[2]).T.tolist()

            if not gt_label_all:
                correct_point_all = correct_point
                gt_label_all = gt_label
                pred_label_all = pred_label
            else:
                for i in range(len(gt_label)):
                    correct_point_all[i] += correct_point[i]
                    gt_label_all[i].extend(gt_label[i])
                    pred_label_all[i].extend(pred_label[i])
            
            dataloader_tqdm.set_description(f'Epoch [{epoch}/{args.epochs}]')
        
        # acc = sum(correct_point_all) / dataloader.dataset.numel()
        acc = sum(correct_point_all) / (4 * dataloader.dataset.numel())
        # acc_list = [element / dataloader.dataset.firepoint_per_channel() for element in correct_point_all]
        acc_list = [element / (4 * dataloader.dataset.firepoint_per_channel()) for element in correct_point_all]
        # f1_list = [f1_score(gt_label_all[i], pred_label_all[i]) for i in range(dataloader.dataset.channels())]
        # recall_list = [recall_score(gt_label_all[i], pred_label_all[i]) for i in range(dataloader.dataset.channels())]
        f1_list = None
        recall_list = None
        
    return acc, acc_list, f1_list, recall_list


def plot(h_pred, h, s_pred, s, sample=0, count=0, plt_step=30):
    fig, axs = plt.subplots(h_pred.shape[-1], 1, figsize=(10, 8))
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    labels = ['threshold', 'h_pred', 'h', 's_pred', 's']

    for i, ax in enumerate(axs):
        h_pred_i = h_pred[sample, :plt_step, i].tolist()
        h_i = h[sample, :plt_step, i].tolist()
        s_pred_i = s_pred[sample, :plt_step, i].tolist()
        s_i = s[sample, :plt_step, i].tolist()

        # if i == 1:
        #     filename = "plot_data.json"
        #     if not os.path.exists(filename):
        #         with open(filename, 'w', encoding="utf-8") as f:
        #             pass
        #     if os.path.getsize(filename) == 0:
        #         data = []
        #     else:
        #         with open(filename, "r", encoding="utf-8") as f:
        #             data = json.load(f)
        #     data.append([h_pred_i, h_i, s_pred_i, s_i])
        #     with open(filename, 'w', encoding="utf-8") as f:
        #         json.dump(data, f, ensure_ascii=False, indent=4)

        x_h = list(range(0, len(h_pred_i) + 1))
        x_s_pred = [idx + 1 for idx, value in enumerate(s_pred_i) if value == 1.0]
        x_s = [idx + 1 for idx, value in enumerate(s_i) if value == 1.0]

        h_pred_plt = [0] + h_pred_i
        h_plt = [0] + h_i
        s_pred_plt = [1] * len(x_s_pred)
        s_plt = [1] * len(x_s)

        ax.axhline(1, color='gray', linestyle='--', linewidth = 1)
        ax.plot(x_h, h_pred_plt, 'dodgerblue', label=labels[1], linewidth = 1)
        ax.plot(x_h, h_plt, 'limegreen', label=labels[2], linewidth = 1)
        ax.plot(x_s_pred, s_pred_plt, 'orange', marker='*', markersize=8, linestyle='', label=labels[3])
        ax.plot(x_s, s_plt, 'r.', markersize=5, label=labels[4])
        ax.set_xlim((0, plt_step))
        ax.set_xticks(np.arange(0, plt_step + 1, 1 if plt_step <= 20 else plt_step // 20 + 1))
        ax.set_ylim((-1, 3))
        ax.set_yticks(np.arange(-1, 3, 1))
        if i == len(axs) - 1:
            ax.set_xlabel('timestep')
    
    plt.figlegend(labels, loc='lower center', ncol=5, fontsize='medium')
    plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # [left, bottom, right, top]
    # plt.savefig(f'{sample:03d}.png', dpi=1200, format='png')
    plt.savefig(f'./plot/{count:03d}.png')
    # breakpoint()
    

if __name__ == "__main__":
    args = parser.parse_args()

    logger = logger_setup(args.train_log_path)

    torch.cuda.set_device(args.device)
    if args.seed is not None:
        set_seed(args.seed)

    train_set = BasicDataset(args.data_dir, train=True)
    valid_set = BasicDataset(args.data_dir, train=False)

    train_dataloader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    valid_dataloader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False)

    logger.info(args.device)

    model = get_model(args)
    model = model.to(args.device)
    
    logger.info(f"Number of parameters of model: {sum([param.nelement() for param in model.parameters()])}")

    if args.load_checkpoint_file is None:
        epoch = 0
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0, last_epoch=-1)

        acc_max = 0
        if not os.path.exists(os.path.dirname(args.save_checkpoint_dir)):
            os.makedirs(os.path.dirname(args.save_checkpoint_dir))
        
        while True:
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()
            train_acc = train(model, train_dataloader, optimizer)
            logger.debug(f"epoch:{epoch}/{args.epochs}, on train set: acc = {train_acc:.4f}")
            scheduler.step()
            
            # acc, acc_list, f1_list, recall_list = valid(model, valid_dataloader, is_plot=True if epoch == args.epochs - 1 else False)
            acc, acc_list, f1_list, recall_list = valid(model, valid_dataloader, is_plot=False)
            # logger.info(f"epoch:{epoch}/{args.epochs}, on validation set: acc = {acc:.4f}, " \
            #             f"acc_list = {[round(num, 4) for num in acc_list]}, " \
            #             f"f1_score = {[round(num, 4) for num in f1_list]}, " \
            #             f"recall = {[round(num, 4) for num in recall_list]}.")
            logger.info(f"epoch:{epoch}/{args.epochs}, on validation set: acc = {acc:.4f}, " \
                        f"acc_list = {[round(num, 4) for num in acc_list]}, " )
            
            if acc > acc_max:
                torch.save(model, os.path.join(args.save_checkpoint_dir, f'checkpoint_max.pth'))
            torch.save(model, os.path.join(args.save_checkpoint_dir, f'checkpoint_latest.pth'))
            epoch += 1

            if epoch >= args.epochs:
                print("Finish? [yes/no]")
                prompt = input()
                if prompt == "no":
                    print("How many extra epochs do you want to execute?")
                    temp = input()
                    args.epochs += int(temp)
                else:
                    break
    else:
        epoch = args.epochs - 1
        acc, acc_list, f1_list, recall_list = valid(model, valid_dataloader, is_plot=True)
        logger.info(f"epoch:{epoch}/{args.epochs}, on validation set: acc = {acc:.4f}, " \
                    f"acc_list = {[round(num, 4) for num in acc_list]}, " \
                    f"f1_score = {[round(num, 4) for num in f1_list]}, " \
                    f"recall = {[round(num, 4) for num in recall_list]}.")
    