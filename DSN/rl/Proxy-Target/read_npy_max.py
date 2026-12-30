import numpy as np
import sys
import os
import argparse

def get_max_from_npy(file_path):
    """
    读取 .npy 文件并打印最大值
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    try:
        data = np.load(file_path)
        max_val = np.max(data)
        print(f"File: {file_path}")
        print(f"Max value: {max_val}")
        return max_val
    except Exception as e:
        print(f"Error reading file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Read .npy file and print max value')
    parser.add_argument('--file_path', type=str, help='Path to the .npy file')
    args = parser.parse_args()

    get_max_from_npy(args.file_path)
