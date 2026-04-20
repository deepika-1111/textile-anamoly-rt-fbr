import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    def __init__(self, input_dim=2):
        super(Autoencoder, self).__init__()

        # 🔹 ENCODER (compress data)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 2)
        )

        # 🔹 DECODER (reconstruct data)
        self.decoder = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# 🔹 Test model (optional)
if __name__ == "__main__":
    model = Autoencoder()
    sample_input = torch.tensor([[5.0, 50.0]])
    output = model(sample_input)

    print("Input:", sample_input)
    print("Reconstructed Output:", output)