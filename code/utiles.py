from torch.autograd import grad
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pandas as pd

class CriticUpdater:
    def __init__(self, critic, critic_optimizer, eps, ones, lambd=10):
        self.critic = critic
        self.critic_optimizer = critic_optimizer
        self.eps = eps
        self.ones = ones
        self.lambd = lambd

    def __call__(self, real, fake,label_hot):
        real = real.detach()
        fake = fake.detach()
        label_hot = label_hot.detach()
        self.critic.zero_grad()
        self.eps.uniform_(0, 1)
        interp = (self.eps * real + (1 - self.eps) * fake).requires_grad_()
        grad_d = grad(self.critic(interp,label_hot), interp, grad_outputs=self.ones,
                      create_graph=True)[0]
        grad_d = grad_d.view(real.shape[0], -1)
        grad_penalty = ((grad_d.norm(dim=1) - 1)**2).mean() * self.lambd
        w_dist = self.critic(fake,label_hot).mean() - self.critic(real,label_hot).mean()
        loss = w_dist + grad_penalty
        loss.backward()
        self.critic_optimizer.step()
        self.loss_value = loss.item()

def mask_norm(diff, mask):
    dim = 1, 2, 3
    return ((diff * mask).sum(dim) / mask.sum(dim)).mean()

def mask_data(data, mask, tau):
    return mask * data + (1 - mask) * tau

def mkdir(path):
    path.mkdir(parents=True, exist_ok=True)
    return

def one_hot(batch,depth):
    ones = torch.eye(depth)
    return ones.index_select(0,batch)
class ToTensor(object):
    def __call__(self, sample):
        data,label,mask = sample['real_data'], sample['label'], sample['real_mask']
        data = data.transpose((2, 0, 1))
        mask = mask.transpose((2, 0, 1))
        return {'real_data': torch.from_numpy(data).to(torch.float32),
                'label': torch.from_numpy(label),
                'real_mask': torch.from_numpy(mask).to(torch.float32)
                }
class MyDataset(Dataset):
    def __init__(self, opt,transform=None):
        self.data = pd.read_csv(opt.d_file, header=0, index_col=0,sep=",")
        self.mask = pd.read_csv(opt.m_file, header=0, index_col=0, sep=",")
        d = pd.read_csv(opt.c_file, header=0, index_col=False)  
        self.data_cls = np.arange(self.data.shape[1]) % 10
        # print('*cls'*10,self.data_cls)
        self.transform = transform
        self.fig_h = opt.img_size  
    def __len__(self):
        # return len(self.data.shape[1])
        return self.data.shape[1]

    def __getitem__(self, idx):
        # Lấy vector biểu hiện gen của 1 tế bào
        vec_data = self.data.iloc[:, idx].values
        vec_mask = self.mask.iloc[:, idx].values

        # Xác định số phần tử mục tiêu (ma trận vuông)
        target_len = self.fig_h * self.fig_h

        # --- Xử lý dữ liệu biểu hiện ---
        if len(vec_data) < target_len:
            pad_len = target_len - len(vec_data)
            vec_data = np.pad(vec_data, (0, pad_len), 'constant')
        elif len(vec_data) > target_len:
            vec_data = vec_data[:target_len]

        # --- Xử lý mask ---
        if len(vec_mask) < target_len:
            pad_len = target_len - len(vec_mask)
            vec_mask = np.pad(vec_mask, (0, pad_len), 'constant')
        elif len(vec_mask) > target_len:
            vec_mask = vec_mask[:target_len]

        # Reshape về ma trận vuông
        data = vec_data.reshape(self.fig_h, self.fig_h, 1).astype('float')
        mask = vec_mask.reshape(self.fig_h, self.fig_h, 1).astype('float')

        # Lấy nhãn lớp
        label = np.array(self.data_cls[idx]).astype('int32')

        # Tạo sample
        sample = {'real_data': data, 'label': label, 'real_mask': mask}

        # Áp dụng transform nếu có
        if self.transform:
            sample = self.transform(sample)

        return sample


class GeneratorLoss(nn.Module):
    def __init__(self):
        super(GeneratorLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
    def forward(self,data_loss,out_images,real_images):
        adversarial_loss = data_loss
        image_loss = self.mse_loss(out_images, real_images)
        return image_loss + 0.1 * adversarial_loss