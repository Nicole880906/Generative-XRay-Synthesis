import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch import optim
from vq_vae import VQVAE
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from torchvision import datasets, transforms


# Hyperparameters
LR = 1e-3
EPOCHS = 20
BATCH_SIZE = 64
LATENT_DIM = 128
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Using device: {DEVICE}")

Residual_Layer = 2
Residual_Hiddens = 32
Embedding_Dim = 64
Embeddings = 512
Commitment_Cost = 0.25


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(root="./data/train", transform=transform)
test_dataset = datasets.ImageFolder(root="./data/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = VQVAE(in_channels=3, num_hiddens=128, num_residual_layers=Residual_Layer, num_residual_hiddens=Residual_Hiddens, 
              num_embeddings=Embeddings, embedding_dim=Embedding_Dim, commitment_cost=Commitment_Cost).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, amsgrad=False)

OUTPUT_DIR = "vq"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

loss_history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0
    for i, (data, _) in enumerate(train_loader):
        data = data.to(DEVICE)
        optimizer.zero_grad()
        vq_loss, recon, _ = model(data)
        recon_error = F.mse_loss(recon, data)
        loss = recon_error + vq_loss
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"VQ-VAE Epoch {epoch} | Loss: {avg_loss:.6f}")
    
    save_image(recon[:16], f'vq/epoch_{epoch}.png', nrow=4)

plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS + 1), loss_history, label='Total Loss (MSE + VQ)')
plt.title("VQ-VAE Training Loss (Mean Pixel Error)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("vq/vq_loss_curve.png")
torch.save(model.state_dict(), "vq/vq_chest_xray.pt")