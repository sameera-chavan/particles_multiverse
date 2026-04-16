import torch
import torch.nn as nn

class AbstractGenerator(nn.Module):
    def __init__(self, latent_dim=16, base_channels=64):
        super(AbstractGenerator, self).__init__()
        
        # Linear map mapping the latent vector (e.g. 16-D) 
        # to a spatial tensor of size (base_channels*4) x 8 x 8
        self.init_size = 8
        self.l1 = nn.Sequential(
            nn.Linear(latent_dim, (base_channels * 4) * self.init_size ** 2),
            nn.SiLU() # SiLU (Swish) gives very smooth gradients and outputs!
        )
        
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(base_channels * 4),
            nn.Upsample(scale_factor=2), # -> 16x16
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels * 4, 0.8),
            nn.SiLU(),
            
            nn.Upsample(scale_factor=2), # -> 32x32
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels * 2, 0.8),
            nn.SiLU(),
            
            nn.Upsample(scale_factor=2), # -> 64x64
            nn.Conv2d(base_channels * 2, base_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels, 0.8),
            nn.SiLU(),
            
            nn.Upsample(scale_factor=2), # -> 128x128
            nn.Conv2d(base_channels, 3, 3, stride=1, padding=1),
            nn.Tanh() # Output in range [-1, 1]
        )

        self._initialize_weights()

    def _initialize_weights(self):
        # We manually apply specific random weights to ensure "interesting" patterns 
        # without any training. Large weight variances produce intricate high-frequency patterns.
        # This acts as our "pre-trained abstract art generator".
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.05)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, z):
        out = self.l1(z)
        out = out.view(out.shape[0], -1, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img

# Factory function
def get_model(latent_dim=16):
    model = AbstractGenerator(latent_dim=latent_dim)
    model.eval() # Must set to eval since we are not training
    # For speed, disable gradients
    for param in model.parameters():
        param.requires_grad = False
    return model
