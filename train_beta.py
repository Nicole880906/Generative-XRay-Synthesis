import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch import optim
from beta_vae import BetaVAE
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from torchvision import datasets, transforms

LR = 1e-3
BETA = 2
EPOCHS = 20
BATCH_SIZE = 64
LATENT_DIM = 128
Embedding_Dim = 64
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Using device: {DEVICE}")

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(root="./data/train", transform=transform)
test_dataset = datasets.ImageFolder(root="./data/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = BetaVAE(in_channels=3, num_hiddens=128, embedding_dim=Embedding_Dim, latent_dim=LATENT_DIM, beta=BETA).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=LR)

OUTPUT_DIR = "beta"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

loss_history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0
    for i, (data, _) in enumerate(train_loader):
        data = data.to(DEVICE)
        optimizer.zero_grad()
        recon, mu, logvar = model(data)
        loss = model.loss_function(recon, data, mu, logvar)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Beta-VAE Epoch {epoch} | Loss: {avg_loss:.6f}")

    model.eval()
    with torch.no_grad():
        z = torch.randn(16, LATENT_DIM).to(DEVICE)
        samples = model.decoder(model.decoder_input(z))
        save_image(samples, f'beta/epoch_{epoch}.png', nrow=4)

        save_image(recon[:16], f'beta/epoch_{epoch}_recon.png', nrow=4)

plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS + 1), loss_history, label='Total Loss (MSE + KLD)')
plt.title("Beta-VAE Training Loss (Mean Pixel Error)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("beta/beta_loss_curve.png")
torch.save(model.state_dict(), "beta/beta_chest_xray.pt")
