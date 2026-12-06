import torch
from torch.utils.data import DataLoader
from dataset import FERDataset

if __name__ == '__main__':
    # ==========================================
    # 测试 1：看看单张图片的提取正不正常
    # ==========================================
    print("--- 测试 1：单张图片测试 ---")
    dataset = FERDataset(csv_file='data/fer2013.csv')
    print(f"数据集总共有: {len(dataset)} 张图片")

    img_tensor, label = dataset[0]
    print(f"单张图片维度: {img_tensor.shape}")  # 应该是 [1, 48, 48]
    print(f"图片像素范围: {img_tensor.min().item()} 到 {img_tensor.max().item()}")
    print(f"表情标签: {label.item()}\n")

    # ==========================================
    # 测试 2： DataLoader 打包
    # ==========================================
    print("--- 测试 2：DataLoader 打包测试 ---")
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    images, labels = next(iter(dataloader))

    print(f"打包后的图片维度: {images.shape}")

    print(f"打包后的标签维度: {labels.shape}")
    print(f"这批标签的具体值: {labels}")
