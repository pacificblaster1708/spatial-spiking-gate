import torch.nn as nn
from models.spike_layer_adaptive import AdLIFAct, SpikeConv, SpikeLinear, SpikeModule, SpikeBatchNorm

class SpikeModel_dgcnn(SpikeModule):

    def __init__(self, model: nn.Module, step=2):
        super().__init__()
        self.model = model
        self.step = step

        self.LIFstep = step
        self.nnLIFAct = AdLIFAct

        self.spike_module_refactor(self.model)

    def build_lif(self):
        return self.nnLIFAct(step=self.LIFstep)

    def spike_module_refactor(self, module: nn.Module, step=1):
        """
        Recursively replace the normal conv1d and Linear layer to SpikeLayer
        """
    
        for name, child_module in module.named_children():

            if isinstance(child_module, nn.Conv1d):
                setattr(module, name, SpikeConv(child_module, step=step))

            elif isinstance(child_module, nn.Linear):
                setattr(module, name, SpikeLinear(child_module, step=step))

            elif isinstance(child_module, nn.ReLU):
                setattr(module, name, self.build_lif())

            elif isinstance(child_module, nn.BatchNorm1d):
                setattr(module, name, SpikeBatchNorm(child_module, step=step))

            elif isinstance(child_module, nn.Conv2d):
                setattr(module, name, SpikeConv(child_module, step=step))

            elif isinstance(child_module, nn.BatchNorm2d):
                setattr(module, name, SpikeBatchNorm(child_module, step=step))
            
            elif isinstance(child_module, nn.LeakyReLU):
                setattr(module, name, self.build_lif())

            else:
                self.spike_module_refactor(child_module, step=step)

    def forward(self, pos):
        if pos.dim() == 3:
            pos = pos.repeat(self.step, 1, 1, 1)
        else:
            print('pos is error')
        
        out = self.model(pos)
        out = out["x"]

        if len(out.shape) == 3:
            out = out.mean([0])
        else:
            print('output is error')

        return {
            "x": out,              # (B, C)
        }
    
    def set_spike_state(self, use_spike=True):
        self._spiking = use_spike
        for m in self.model.modules():
            if isinstance(m, SpikeModule):
                m.set_spike_state(use_spike)

    def set_spike_before(self, name):
        self.set_spike_state(False)
        for n, m in self.model.named_modules():
            if isinstance(m, SpikeModule):
                m.set_spike_state(True)
            if name == n:
                break