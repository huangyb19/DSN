import os
import shutil
class_num = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

from sj.spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

# dataset = CIFAR10DVS(root='./data/CIFAR10DVS', 
#                       data_type='frame',   # or 'event'
#                       frames_number=8,
#                       split_by='number')

# use absolute path
root = '/path/to/cifar10dvs'

for cn in class_num:
    source = os.path.join(root, cn)
    target = os.path.join(root, 'test', cn)
    if not os.path.exists(target):
        os.makedirs(target)

    for i in range(100):
        os.symlink(os.path.join(source, f'cifar10_{cn}_{i}.npz'), os.path.join(target, f'cifar10_{cn}_{i}.npz'))

    target = os.path.join(root, 'train', cn)
    if not os.path.exists(target):
        os.makedirs(target)
    for i in range(100, 1000):

        os.symlink(os.path.join(source, f'cifar10_{cn}_{i}.npz'), os.path.join(target, f'cifar10_{cn}_{i}.npz'))

