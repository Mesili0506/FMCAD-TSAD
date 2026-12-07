import torch
import torch.nn.functional as F
class MedianPool1d(torch.nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super(MedianPool1d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size
        self.padding = padding

    def forward(self, x):
        # 添加 padding
        if self.padding > 0:
            x = F.pad(x, (self.padding, self.padding), mode='reflect')

        # 展开输入，使用 unfold 将窗口展开
        unfolded = x.unfold(2, self.kernel_size, self.stride)

        # 计算中值
        median_val, _ = unfolded.median(dim=-1)

        return median_val