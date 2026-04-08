import torch
import numpy as np
from torch.utils.data import Dataset
import cv2
import os

class N2VMasker:
    def __init__(self, mask_ratio=0.01, radius=2):
        self.mask_ratio = mask_ratio
        self.radius = radius

    def __call__(self, img):
        c, h, w = img.shape
        # 生成带通道维度的mask，形状 [1, H, W]，和img完全一致
        mask = torch.rand(1, h, w) < self.mask_ratio
        target = img.clone()
        input_img = img.clone()
        coords = torch.where(mask[0])
        for i, j in zip(coords[0], coords[1]):
            ni = np.random.randint(max(0, i-self.radius), min(h, i+self.radius+1))
            nj = np.random.randint(max(0, j-self.radius), min(w, j+self.radius+1))
            input_img[:, i, j] = img[:, ni, nj]
        return input_img, target, mask

class DenoisingDataset(Dataset):
    def __init__(self, root_dir, noise_type='gaussian', patch_size=128):
        all_files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        self.paths = sorted(all_files)[:20]
        self.noise_type = noise_type
        self.patch_size = patch_size
        self.masker = N2VMasker()

    def add_noise(self, img):
        if self.noise_type == 'gaussian':
            return img + torch.randn_like(img) * (25 / 255.0)
        elif self.noise_type == 'poisson':
            img_np = img.numpy()
            vals = 2 ** np.ceil(np.log2(len(np.unique(img_np)) + 1e-5))
            return torch.from_numpy(np.random.poisson(np.maximum(0, img_np)*vals)/vals).float()
        return img

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        # 强制灰度读取，校验读取成功
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"图像读取失败！路径: {img_path}")
        
        # 终极强制转单通道
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif len(img.shape) == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        h, w = img.shape
        ph = pw = self.patch_size
        
        # 统一patch尺寸
        if h < ph or w < pw:
            img = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_CUBIC)
        
        # 随机裁剪
        x = np.random.randint(0, img.shape[0] - ph + 1)
        y = np.random.randint(0, img.shape[1] - pw + 1)
        patch = img[x:x+ph, y:y+pw]
        
        # 强制单通道张量
        patch_tensor = torch.from_numpy(patch).float() / 255.0
        if patch_tensor.ndim == 2:
            patch_tensor = patch_tensor.unsqueeze(0)
        if patch_tensor.shape[0] != 1:
            raise ValueError(f"patch_tensor不是单通道！当前形状: {patch_tensor.shape}")

        # N2V逻辑：先掩膜，再加噪
        masked_patch, target_patch, mask = self.masker(patch_tensor)
        noisy_patch = self.add_noise(masked_patch)
        
        # 最终校验
        assert noisy_patch.shape[0] == 1, f"noisy_patch通道错误！{noisy_patch.shape}"
        assert target_patch.shape[0] == 1, f"target_patch通道错误！{target_patch.shape}"
        assert mask.shape[0] == 1, f"mask通道错误！{mask.shape}"
        
        return noisy_patch, target_patch, mask

    def __len__(self):
        return len(self.paths)