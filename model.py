"""
model.py - CNN-BiLSTM para prediccion simultanea de daño D y RUL.
Robusto a ventanas chicas: usa padding 'same' y MaxPool1d(k=2, ceil).
"""
import torch
import torch.nn as nn


class CNNEncoder1D(nn.Module):
    """3 bloques Conv1d(same) + BN + ReLU + MaxPool(2,ceil) + Dropout."""
    def __init__(self, in_channels, channels=(32, 64, 128),
                 kernel_size=3, p_drop=0.1):
        super().__init__()
        layers = []
        c_prev = in_channels
        for c in channels:
            layers += [
                nn.Conv1d(c_prev, c, kernel_size=kernel_size,
                          padding=kernel_size // 2),
                nn.BatchNorm1d(c),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, ceil_mode=True),
                nn.Dropout(p_drop),
            ]
            c_prev = c
        self.net = nn.Sequential(*layers)
        self.out_channels = c_prev

    def forward(self, x):
        # x: (B, C, T)
        return self.net(x)


class CNNBiLSTMRUL(nn.Module):
    """CNN-BiLSTM multi-tarea: salida (B, 2) = [D, RUL]."""
    def __init__(self, in_features, hidden=128, lstm_layers=2, window=None):
       # 'window' se acepta por compatibilidad con train.py pero no se usa:
       # la red es robusta a cualquier longitud de secuencia gracias a padding='same'.
        super().__init__()
        self.encoder = CNNEncoder1D(in_features)
        enc_out = self.encoder.out_channels
        self.lstm = nn.LSTM(enc_out, hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True,
                            dropout=0.2 if lstm_layers > 1 else 0.0)
        self.head_D   = nn.Linear(2 * hidden, 1)
        self.head_rul = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        # x: (B, window, F) -> (B, F, window)
        x = x.transpose(1, 2)
        z = self.encoder(x)                 # (B, C, T')
        z = z.transpose(1, 2)               # (B, T', C)
        out, _ = self.lstm(z)               # (B, T', 2H)
        h = out[:, -1, :]                   # (B, 2H)
        rul = torch.sigmoid(self.head_rul(h)).squeeze(-1)  # (B,)
        D   = torch.sigmoid(self.head_D(h)).squeeze(-1)    # (B,)
        return {"rul": rul, "D": D}
    
    
def rul_loss(pred, target, **kwargs):
    """MSE sobre RUL. pred es dict {'rul','D'}, target es 1D."""
    return nn.functional.mse_loss(pred["rul"], target)