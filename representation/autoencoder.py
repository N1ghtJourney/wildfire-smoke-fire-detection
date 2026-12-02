import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    """128x128 RGB -> latent_dim -> 128x128 RGB."""

    def __init__(self, latent_dim=256):
        super().__init__()

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

        self.encoder = nn.Sequential(
            down(3, 32), down(32, 64), down(64, 128), down(128, 256),  # 128 -> 8
            nn.Flatten(), nn.Linear(256 * 8 * 8, latent_dim),
        )
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)
        self.decoder = nn.Sequential(
            up(256, 128), up(128, 64), up(64, 32),                      # 8 -> 64
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),           # 64 -> 128
        )

    def forward(self, x):
        z = self.encoder(x)
        h = self.fc(z).view(-1, 256, 8, 8)
        return self.decoder(h), z


if __name__ == "__main__":
    m = ConvAutoencoder()
    r, z = m(torch.rand(4, 3, 128, 128))
    print(r.shape, z.shape)  # (4,3,128,128) (4,256)