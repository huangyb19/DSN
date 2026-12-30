import functools

import torch

import time


def contiguous(fn):
    @functools.wraps(fn)
    def wrapper(ctx, *args, **kwargs):
        return fn(ctx,
                  *(i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args),
                  **{k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()})
    return wrapper


def timer(func):
    count = 0
    total = 0
    flag = False
    def wrapper(*args, **kwargs):
        nonlocal count, total, flag

        torch.cuda.synchronize()
        start = time.time()

        output = func(*args, **kwargs)

        torch.cuda.synchronize()
        end = time.time()

        count += 1
        if flag:
            total += end - start
            if count == 100:
                B, T, D = args[1].shape
                print(f"Tensor {B}x{T}x{D}: Average time for {func.__name__} over {count} runs: {total / count:.6f} seconds.")
                flag = False
                count = 0
                total = 0
        elif count == 100:
            flag = True
            count = 0
        else:
            pass
        
        return output
    return wrapper