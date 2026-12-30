import torch
import torchvision
from torchvision import transforms

from torch.utils.data.dataloader import default_collate
from torchvision.transforms import transforms
from torchvision.transforms.functional import InterpolationMode

from .utils import ClassificationPresetTrain, RandomMixup, RandomCutmix


def get_train_dataloader(args):
    mixup_transforms = []
    mixup_transforms.append(RandomMixup(args.class_num, p=1.0, alpha=0.2))
    mixup_transforms.append(RandomCutmix(args.class_num, p=1.0, alpha=1.))
    mixupcutmix = torchvision.transforms.RandomChoice(mixup_transforms)
    collate_fn = lambda batch: mixupcutmix(*default_collate(batch))  # noqa: E731

    if args.class_num == 10:
        transform_train = ClassificationPresetTrain(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010), 
            interpolation=InterpolationMode('bilinear'),
            auto_augment_policy='ta_wide',
            random_erase_prob=0.1
        )
        train_set = torchvision.datasets.CIFAR10(
                root=args.data_dir,
                train=True,
                transform=transform_train,
                download=True)
    elif args.class_num == 100:
        transform_train = ClassificationPresetTrain(
            mean=(0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
            std=(0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
            interpolation=InterpolationMode('bilinear'),
            auto_augment_policy='ta_wide',
            random_erase_prob=0.1)
        train_set = torchvision.datasets.CIFAR100(
            root=args.data_dir,
            train=True,
            transform=transform_train,
            download=True)
    else:
        raise NotImplementedError(args.class_num)
    
    train_data_loader = torch.utils.data.DataLoader(
        dataset=train_set,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=args.j,
        pin_memory=True
    )

    return train_data_loader
    

def get_test_dataloader(args):
    if args.class_num == 10:
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        test_set = torchvision.datasets.CIFAR10(
                root=args.data_dir,
                train=False,
                transform=transform_test,
                download=True)
    elif args.class_num == 100:
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343), 
                                 (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)),
        ])
        test_set = torchvision.datasets.CIFAR100(
            root=args.data_dir,
            train=False,
            transform=transform_test,
            download=True)
    else:
        raise NotImplementedError(args.class_num)
    
    test_data_loader = torch.utils.data.DataLoader(
        dataset=test_set,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.j,
        pin_memory=True
    )

    return test_data_loader