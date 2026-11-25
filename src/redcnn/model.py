import torch 
from torch import nn

class RED_CNN(nn.Module):
    def __init__(self, fmap=96, kernel_size = 5):
        super().__init__()

        self.conv1 = nn.Conv2d(1, fmap, kernel_size, stride = 1, padding = 0)
        self.conv2 = nn.Conv2d(fmap, fmap, kernel_size)
        self.conv3 = nn.Conv2d(fmap, fmap, kernel_size)
        self.conv4 = nn.Conv2d(fmap, fmap, kernel_size)
        self.conv5 = nn.Conv2d(fmap, fmap, kernel_size)

        self.deconv5 = nn.ConvTranspose2d(fmap, fmap, kernel_size)
        self.deconv4 = nn.ConvTranspose2d(fmap, fmap, kernel_size)
        self.deconv3 = nn.ConvTranspose2d(fmap, fmap, kernel_size)
        self.deconv2 = nn.ConvTranspose2d(fmap, fmap, kernel_size)
        self.deconv1 = nn.ConvTranspose2d(fmap, 1, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.relu = nn.ReLU()

        # Encoder
        e1 = self.relu(self.conv1(x))
        e2 = self.relu(self.conv2(e1))
        e3 = self.relu(self.conv3(e2))
        e4 = self.relu(self.conv4(e3))
        e5 = self.relu(self.conv5(e4))

        # Decoder
        d5 = self.relu(self.deconv5(e5) + e4)
        d4 = self.relu(self.deconv4(d5))
        d3 = self.relu(self.deconv3(d4) + e2)
        d2 = self.relu(self.deconv2(d3))

        return self.relu(self.deconv1(d2) + x)
