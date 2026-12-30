import torch

ckpt = torch.load("mem_pred_d8k8_c3(relu(c2(c1(x))+c1(x)))_125.pkl")

print(ckpt)

