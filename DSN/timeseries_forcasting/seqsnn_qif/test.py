import torch

def create_symmetric_matrix(L):
    # 创建索引张量
    idx = torch.arange(L)
    
    # 计算 |i - j| 矩阵
    diff = torch.abs(idx.view(-1, 1) - idx.view(1, -1))
    
    # 计算矩阵值 L - 1 - |i - j|，并限制最小值为 0
    matrix = torch.clamp(L - 1 - diff, min=0)
    
    return matrix

print(create_symmetric_matrix(6))