import torch
import os
import argparse
import yaml
import random
import numpy as np

# this spikingjelly package is modified to hook the membrane potential before firing
from spikingjelly.activation_based.neuron import LIFNode
from generator_utils import generate_signal

from psn import LIFQtrick


parser = argparse.ArgumentParser(description='Demo of argparse')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--config', type=str, default='./config_ivt.yml')
parser.add_argument('--mode', type=str, default='regular')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_spiking_neurons(config):
    lif_nodes = []
    for node_param in config['nodes']:
        # lif_node = LIFNode(
        #     tau=node_param['tau'], 
        #     v_reset=None if node_param['v_reset'] == 'None' else node_param['v_reset'],
        #     detach_reset=True, 
        #     step_mode='m',
        #     backend="torch",
        # )
        lif_node = LIFQtrick(tau=node_param['tau'])
        lif_nodes.append(lif_node)
    return lif_nodes


def generate_dataset(x, config):
    # x: shape = [channel, T, N]

    lif_nodes = generate_spiking_neurons(config=config)
    s = []
    h = []

    for i, lif_node in enumerate(lif_nodes):
        spike, hidden_state = lif_node(x[i])
        s.append(spike)
        h.append(hidden_state)
    
    x = x.transpose(0, 2).contiguous()
    s = torch.stack(s).transpose(0, 2).contiguous()
    h = torch.stack(h).transpose(0, 2).contiguous()

    # print(s[0])
    print(torch.mean(s, dim=0))
    print(torch.mean(s))

    return x, s, h


def save_dataset(x, s, h, data_dir, filename):
    np.save(os.path.join(data_dir, f"x_{filename}.npy"), x)
    np.save(os.path.join(data_dir, f"s_{filename}.npy"), s)
    np.save(os.path.join(data_dir, f"h_{filename}.npy"), h)


def generate_normal(config, data_dir, sample, filename):
    x = torch.normal(config['mean'], config['std'], (len(config['nodes']), config['timestep'], sample))
    x, s, h = generate_dataset(x, config)
    save_dataset(x, s, h, data_dir, filename)


def generate_regular(config, x, data_dir, filename):
    x = torch.tensor(np.array(x)).transpose(0, 1).contiguous().repeat(len(config['nodes']), 1, 1)
    x, s, h = generate_dataset(x, config)
    print(x.shape)
    save_dataset(x, s, h, data_dir, filename)


def main():
    args = parser.parse_args()

    set_seed(args.seed)
    
    with open(args.config, 'r', encoding='utf-8') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    
    if args.mode == "normal":
        data_dir = f"./data_ivt/mean_{config['mean']}_std_{config['std']}_timestep_{config['timestep']}/"
        if not os.path.exists(os.path.dirname(data_dir)):
            os.makedirs(os.path.dirname(data_dir))
        
        with open(os.path.join(data_dir, f"config.yml"), "w") as f:
            yaml.dump(config, f)

        generate_normal(config, data_dir, 10000, 'train')
        generate_normal(config, data_dir, 1000, 'test')

    elif args.mode == "regular":
        data_dir = f"./data_ivt/regular_timestep_{config['timestep']}/"
        if not os.path.exists(os.path.dirname(data_dir)):
            os.makedirs(os.path.dirname(data_dir))
        
        new_config = dict()
        new_config['timestep'] = config['timestep']
        new_config['nodes'] = config['nodes']
        
        with open(os.path.join(data_dir, f"config.yml"), "w") as f:
            yaml.dump(new_config, f)
        
        train_x, test_x = generate_signal(config['timestep'])

        generate_regular(new_config, train_x, data_dir, 'train')
        generate_regular(new_config, test_x, data_dir, 'test')


if __name__ == "__main__":
    main()

