import torch
from torch import nn
from torch.nn import functional as F

class BetaVAE(nn.Module):
    def __init__(self, in_channels, num_hiddens, embedding_dim, latent_dim, beta):
        super(BetaVAE, self).__init__()
        self.beta = beta
        self.latent_dim = latent_dim

        # Encoder: Mirrored from VQ-VAE structure
        self.encoder_backbone = nn.Sequential(
            nn.Conv2d(in_channels, num_hiddens // 2, kernel_size=4, stride=2, padding=1), # 128 -> 64
            nn.ReLU(),
            nn.Conv2d(num_hiddens // 2, num_hiddens, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(num_hiddens, embedding_dim, kernel_size=1, stride=1),               # Bottleneck to embedding_dim
            nn.ReLU(),
            nn.Flatten()
        )
        
        # New flattened size: embedding_dim * 32 * 32
        self.flattened_size = embedding_dim * 32 * 32
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_var = nn.Linear(self.flattened_size, latent_dim)

        # Decoder: Mirrored from VQ-VAE structure
        self.decoder_input = nn.Linear(latent_dim, self.flattened_size)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (embedding_dim, 32, 32)),
            nn.ConvTranspose2d(embedding_dim, num_hiddens, kernel_size=3, stride=1, padding=1), # Stay at 32
            nn.ReLU(),
            nn.ConvTranspose2d(num_hiddens, num_hiddens // 2, kernel_size=4, stride=2, padding=1), # 32 -> 64
            nn.ReLU(),
            nn.ConvTranspose2d(num_hiddens // 2, in_channels, kernel_size=4, stride=2, padding=1), # 64 -> 128
            nn.Sigmoid()
        )

    def encode(self, x):
        result = self.encoder_backbone(x)
        return self.fc_mu(result), self.fc_var(result)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # Ensure your forward method doesn't flatten the image at the end
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(self.decoder_input(z)) 
        return recon, mu, logvar

    def loss_function(self, recon_x, x, mu, logvar):
        recon_loss = F.mse_loss(recon_x, x, reduction='mean')
        kld_loss = torch.mean(-0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=1), dim=0)

        return recon_loss + (self.beta * kld_loss)