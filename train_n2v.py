import torch
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import random  # 导入随机模块
from torch.utils.data import DataLoader
from model import UNet
from dataset import DenoisingDataset

# 路径配置
SET14_PATH = r'D:\AAAlyk\expData\Set14'
DIV2K_PATH = r'D:\AAAlyk\expData\DIV2K_train_HR'
SAVE_DIR = r'D:\AAAlyk\experiment\exp8'

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

def train_one_task(noise_type, data_path, task_name):
    print(f"\n>>> 任务: {task_name} | {noise_type}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(1, 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)
    
    # 1. 创建 dataset 实例
    dataset = DenoisingDataset(data_path, noise_type)
    
    # 2. 创建 DataLoader
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    model.train()
    start_time = time.time()  # 开始计时
    for epoch in range(20):
        l_sum = 0
        for inv, tar, msk in loader:
            inv, tar, msk = inv.to(device), tar.to(device), msk.to(device)
            
            # 🔥 修复 mask 维度：3维 [B,H,W] -> 4维 [B,1,H,W]
            if msk.dim() == 3:
                msk = msk.unsqueeze(1)
            
            out = model(inv)
            
            # 🔥 现在形状完全匹配，直接 expand
            mask_1ch = msk.expand_as(out)
            loss = torch.mean((out[mask_1ch] - tar[mask_1ch])**2)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            l_sum += loss.item()
        print(f"Epoch {epoch+1}, Loss: {l_sum/len(loader):.6f}")

    # 计算运行时间
    elapsed_time = time.time() - start_time
    print(f"\n✅ 任务 {task_name} | {noise_type} 训练完成！")
    print(f"⏱️  总运行时间：{elapsed_time:.2f} 秒 ({elapsed_time/60:.2f} 分钟)")

    # 🔥 修复：把 dataset 传给 save_comp，同时随机选一张图
    save_comp(model, dataset, device, task_name, noise_type)

def save_comp(model, dataset, device, task_name, noise_type):
    model.eval()
    
    # 🔥 核心修复：随机选一张图，且 dataset 是传进来的参数
    img_path = random.choice(dataset.paths) 
    print(f"正在测试图片: {os.path.basename(img_path)}") # 打印测试图片名

    img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    
    # 防御性代码：确保是单通道
    if len(img_gray.shape) == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
        
    img_t = torch.from_numpy(img_gray).unsqueeze(0).float() / 255.0

    # 加噪逻辑
    if noise_type == 'gaussian':
        noisy_t = img_t + torch.randn_like(img_t) * (25/255.0)
    else:
        img_np = img_t.numpy()
        vals = 2 ** np.ceil(np.log2(len(np.unique(img_np)) + 1e-5))
        noisy_t = torch.from_numpy(np.random.poisson(np.maximum(0, img_np)*vals)/vals).float()
    
    # 推理并保存
    with torch.no_grad():
        out = model(noisy_t.unsqueeze(0).to(device)).squeeze().cpu().numpy()
    
    imgs = [img_t.squeeze().numpy(), np.clip(noisy_t.squeeze().numpy(),0,1), np.clip(out,0,1)]
    titles = ['Original', f'Noisy ({noise_type})', 'Denoised (N2V)']
    
    plt.figure(figsize=(15, 5))
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.imshow(imgs[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    
    # 保存图片，避免覆盖
    save_path = os.path.join(SAVE_DIR, f"result_{task_name}_{noise_type}_{random.randint(100,999)}.png")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"结果已保存至: {save_path}")

if __name__ == "__main__":
    total_start = time.time()
    for noise in ['gaussian', 'poisson']:
        for path, name in [(SET14_PATH, 'Set14'), (DIV2K_PATH, 'DIV2K')]:
            if os.path.exists(path):
                train_one_task(noise, path, name)

    # 输出全部总时间
    total_time = time.time() - total_start
    print(f"\n🎉 所有任务全部完成！")
    print(f"⏱️  全部总运行时间：{total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")