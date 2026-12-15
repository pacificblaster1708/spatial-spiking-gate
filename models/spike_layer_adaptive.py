import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class SpikeModule(nn.Module):

    def __init__(self):
        super().__init__()
        self._spiking = False

    def set_spike_state(self, use_spike=True):
        self._spiking = use_spike

    def forward(self, x):
        if self._spiking is not True and len(x.shape) == 4:
            x = x.mean([0])
        return x


def spike_activation(x, ste=True, temp=1.0):
    out_s = torch.gt(x, 0.5)
    if ste:
        out_bp = torch.clamp(x, 0, 1)
    else:
        out_bp = torch.clamp(x, 0, 1)
    return (out_s.float() - out_bp).detach() + out_bp


def MPR(s,thresh):

    s[s>1.] = s[s>1.]**(1.0/3.)
    s[s<0.] = -(-(s[s<0.]-1.))**(1.0/3.)+1.
    s[(0.<s)&(s<1.)] = 0.5*torch.tanh(3.*(s[(0.<s)&(s<1.)]-thresh))/np.tanh(3.*(thresh))+0.5
    
    return s


def mem_update(x_in, mem, V_th, decay, grad_scale=1., temp=1.0):
    mem = mem * decay + x_in

    mem2 = MPR(mem.clone(), 0.5)
    spike = spike_activation(mem2 / (V_th + 1e-6), temp=temp)
    mem = mem - spike
    return mem, spike



class AdLIFAct(SpikeModule):

    def __init__(self, step):
        super(AdLIFAct, self).__init__()
        self.step = step
        #self.V_th = nn.Parameter(torch.tensor(1.))
        self.V_th = 1.0
        # self.tau = nn.Parameter(torch.tensor(-1.1))
        self.temp = 3.0
        #self.temp = nn.Parameter(torch.tensor(1.))
        self.grad_scale = 0.1

        # base threshold
        self.base_th = 1.0

        # adaptive strength
        self.alpha = 0.5

    def forward(self, x):
        if self._spiking is not True:
            return F.relu(x)
        if self.grad_scale is None:
            self.grad_scale = 1 / math.sqrt(x[0].numel()*self.step)
        u = torch.zeros_like(x[0])

        out = []
        for i in range(self.step):

            th_feat = torch.sigmoid(x[i])
            self.V_th = self.base_th + self.alpha * th_feat
        
            u, out_i = mem_update(x_in=x[i], mem=u, V_th=self.V_th,
                                  grad_scale=self.grad_scale, decay=1.0, temp=self.temp)
            out += [out_i]
        out = torch.stack(out)

        return out


class SpikeConv(SpikeModule):


    def __init__(self, conv, step=2):
        super(SpikeConv, self).__init__()
        self.conv = conv
        self.step = step

    def forward(self, x):
        if self._spiking is not True:
            return self.conv(x)
        out = []
        for i in range(self.step):
            out += [self.conv(x[i])]
        out = torch.stack(out)
        return out


class SpikeLinear(SpikeModule):

    def __init__(self, linear, step=2):
        super().__init__()
        self.linear = linear
        self.step = step

    def forward(self, x):
        if self._spiking is not True:
            return self.linear(x)
        T, B, C= x.shape
        out = x.reshape(-1, C)
        out = self.linear(out)
        B_o, C_o = out.shape
        out = out.view(T, B, C_o).contiguous()
        return out
    
class SpikeBatchNorm(SpikeModule):

    def __init__(self, BN: nn.BatchNorm1d, step=2):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(BN.num_features)
        self.bn2 = nn.BatchNorm2d(BN.num_features)
        self.bn3 = nn.BatchNorm3d(BN.num_features)
        self.step = step
        
    def forward(self, x):
        if self._spiking is not True:
            return self.BN(x)
        if len(x.shape) == 3:
            # print("BN3", x.shape)
            out = x.permute(1, 2, 0)
            out = self.bn1(out)
            out = out.permute(2, 0, 1).contiguous() 
        elif len(x.shape) == 4:
            # print("BN", len(x.shape), x.shape)
            out = x.permute(1, 2, 0, 3)
            out = self.bn2(out)
            out = out.permute(2, 0, 1, 3).contiguous()
        elif len(x.shape) == 5:
            # print("BN", len(x.shape), x.shape)
            out = x.permute(1, 2, 0, 3, 4)
            out = self.bn3(out)
            out = out.permute(2, 0, 1, 3, 4).contiguous()
        else:
            print('x is error')

        return out
