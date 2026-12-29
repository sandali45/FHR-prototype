from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.sigmoid(self.conv(combined))
        return x * attention_map, attention_map


class ForensicAdaptiveHTRNetV3(nn.Module):
    def __init__(self, num_classes, hidden_size=256):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.attention1 = SpatialAttention(7)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.attention2 = SpatialAttention(7)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d((2, 1), (2, 1))

        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d((2, 1), (2, 1))

        self.height_pool = nn.AdaptiveAvgPool2d((1, None))

        self.sequence_model = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.20,
        )

        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x, input_lengths, return_attention=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x, attention1 = self.attention1(x)
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x, attention2 = self.attention2(x)
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)

        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)

        x = self.height_pool(x)
        x = x.squeeze(2).permute(2, 0, 1).contiguous()

        time_steps = x.size(0)
        safe_lengths = torch.clamp(
            input_lengths,
            min=1,
            max=time_steps,
        ).to(dtype=torch.long, device="cpu")

        packed = pack_padded_sequence(
            x,
            lengths=safe_lengths,
            enforce_sorted=False,
        )
        packed_output, _ = self.sequence_model(packed)
        sequence_features, _ = pad_packed_sequence(
            packed_output,
            total_length=time_steps,
        )

        logits = self.classifier(sequence_features)

        if return_attention:
            return logits, attention1, attention2
        return logits
