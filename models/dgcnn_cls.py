# Modified for CPU support: lazy-free imports and device-local indexing.
import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F




class dgcnn_spiking(nn.Module):
    def __init__(self, opt):
        super(dgcnn_spiking, self).__init__()
        self.opt = opt
        self.k = opt.k

        emb_dims = 1024
        
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                   self.bn1)
        self.conv1leakeyRelu = nn.LeakyReLU(negative_slope=0.2)

        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                   self.bn2)
        self.conv2leakeyRelu = nn.LeakyReLU(negative_slope=0.2)

        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                   self.bn3)
        self.conv3leakeyRelu = nn.LeakyReLU(negative_slope=0.2)

        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                   self.bn4)
        self.conv4leakeyRelu = nn.LeakyReLU(negative_slope=0.2)

        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
                                   self.bn5)
        self.conv5leakeyRelu = nn.LeakyReLU(negative_slope=0.2)

        self.linear1 = nn.Linear(emb_dims*2, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=opt.dp_rate)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=opt.dp_rate)

        self.leakyRelu1 = nn.LeakyReLU(negative_slope=0.2)
        self.leakyRelu2 = nn.LeakyReLU(negative_slope=0.2)

        self.linear3 = nn.Linear(256, opt.output_channels)

    def forward(self, pos):
        if pos.dim() == 3:
            batch_size = pos.size(0)
            x = pos.permute(0,2,1)

            x = self.get_graph_feature(x, k=self.k)
            x = self.conv1(x)
            x = self.conv1leakeyRelu(x)
            x1 = x.max(dim=-1, keepdim=False)[0]

            x = self.get_graph_feature(x1, k=self.k)
            x = self.conv2(x)
            x = self.conv2leakeyRelu(x)
            x2 = x.max(dim=-1, keepdim=False)[0]

            x = self.get_graph_feature(x2, k=self.k)
            x = self.conv3(x)
            x = self.conv3leakeyRelu(x)
            x3 = x.max(dim=-1, keepdim=False)[0]

            x = self.get_graph_feature(x3, k=self.k)
            x = self.conv4(x)
            x = self.conv4leakeyRelu(x)
            x4 = x.max(dim=-1, keepdim=False)[0]

            x = torch.cat((x1, x2, x3, x4), dim=1)

            x = self.conv5(x)
            x = self.conv5leakeyRelu(x)

            x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
            x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
            x = torch.cat((x1, x2), 1)

            x = self.leakyRelu1(self.bn6(self.linear1(x)))
            x = self.dp1(x)
            x = self.leakyRelu2(self.bn7(self.linear2(x)))
            x = self.dp2(x)
            x = self.linear3(x)
            return {
                "x": x,              # (B, L, N, 3)
            }
        else:
            step = pos.size(0)
            batch_size = pos.size(1)
            x = pos.permute(0,1,3,2)

            x = self.get_graph_feature(x[0], k=self.k)
            x = x.unsqueeze(0)
            x = self.conv1(x)
            x1 = x.max(dim=-1, keepdim=False)[0]

            x1 = x1.repeat(step, 1, 1, 1)
            x1 = self.conv1leakeyRelu(x1)
            x1 = x1.max(dim=0, keepdim=True)[0]


            x = self.get_graph_feature(x1[0], k=self.k)
            x = x.unsqueeze(0)
            x = self.conv2(x)
            x2 = x.max(dim=-1, keepdim=False)[0]

            x2 = x2.repeat(step, 1, 1, 1)
            x2 = self.conv2leakeyRelu(x2)
            x2 = x2.max(dim=0, keepdim=True)[0]


            x = self.get_graph_feature(x2[0], k=self.k)
            x = x.unsqueeze(0)
            x = self.conv3(x)
            x3 = x.max(dim=-1, keepdim=False)[0]

            x3 = x3.repeat(step, 1, 1, 1)
            x3 = self.conv3leakeyRelu(x3)
            x3 = x3.max(dim=0, keepdim=True)[0]

            x = self.get_graph_feature(x3[0], k=self.k)
            x = x.unsqueeze(0)
            x = self.conv4(x)
            x4 = x.max(dim=-1, keepdim=False)[0]

            x4 = x4.repeat(step, 1, 1, 1)
            x4 = self.conv4leakeyRelu(x4)
            
            x4 = x4.max(dim=0, keepdim=True)[0]

            x = torch.cat((x1, x2, x3, x4), dim=2)

            x = self.conv5(x)
            _, _, C, H = x.shape
            x = x.reshape(-1, C, H)

            x1 = F.adaptive_max_pool1d(x, 1).view(int(step/step), batch_size, -1)
            x1 = x1.repeat(step, 1, 1)
            x1 = self.conv5leakeyRelu(x1)

            x2 = F.adaptive_avg_pool1d(x, 1).view(int(step/step), batch_size, -1)
            x2 = x2.repeat(step, 1, 1)
            x2 = self.conv5leakeyRelu(x2)

            x = torch.cat((x1, x2), 2)

            x = self.leakyRelu1(self.bn6(self.linear1(x)))
            x = self.dp1(x)

            x = self.leakyRelu2(self.bn7(self.linear2(x)))
            x = self.dp2(x)

            x = self.linear3(x)

            return {
                "x": x,              # (B, L, N, 3)
            }

    def get_loss(self, parinet_out, target, writer=None, it=None, epoch=None, sigma=0.8, label_smoothing=0.0):
        
        x = parinet_out["x"]

        ce_kwargs = {"label_smoothing": label_smoothing} if label_smoothing > 0 else {}
        loss_cls = F.cross_entropy(x, target, **ce_kwargs)
        
        total_loss = loss_cls
        
        if writer is not None:

            writer.add_scalar('train/total_loss', total_loss.item(), it)
      
        return total_loss
    def knn(self, x, k):
        inner = -2*torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x**2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
        return idx
    def get_graph_feature(self, x, k=20, idx=None):
        batch_size = x.size(0)
        num_points = x.size(2)
        x = x.view(batch_size, -1, num_points)
        if idx is None:
            idx = self.knn(x, k=k)   # (batch_size, num_points, k)
        device = x.device

        idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

        idx = idx + idx_base

        idx = idx.view(-1)
    
        _, num_dims, _ = x.size()

        x = x.transpose(2, 1).contiguous()
        feature = x.view(batch_size*num_points, -1)[idx, :]
        feature = feature.view(batch_size, num_points, k, num_dims) 
        x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
        
        feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    
        return feature

