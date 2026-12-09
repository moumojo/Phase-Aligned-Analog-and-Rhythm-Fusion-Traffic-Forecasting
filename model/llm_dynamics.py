"""LLM dynamics forecaster: the LLM-UTP network (GPT-2 mode), unchanged.

Dilated convolutions and three GRUs build a station token from the last 12
steps; two pretrained GPT-2 blocks mix the station tokens; a linear head
predicts the next value.  Layer names match LLM-UTP so its computation is
identical.  Input channels: both are the flow (Stage 2 arrays are like that).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model


def adaptive_fusion(conv_output, weights):
    return (conv_output * weights.view(1, -1, 1, 1)).sum(dim=1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x / (torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True)) + self.eps) * self.gamma


class LLMDynamics(nn.Module):
    def __init__(self, gpt_path, history=12, channels=64, dilations=(1, 2, 4), gru_hidden=12,
                 random_init=False):
        super().__init__()
        self.f1, self.f2, self.f3 = (nn.Linear(history, 256) for _ in range(3))
        self.f4 = nn.Linear(256, history)
        self.feature_fusion_conv = nn.Conv2d(2, 32, kernel_size=3, padding=1)
        self.weights = nn.Parameter(torch.ones(32))
        self.rms_norm_conv = RMSNorm(history)
        self.dilated_conv1, self.dilated_conv2, self.dilated_conv3 = (
            nn.Conv2d(1, channels, kernel_size=3, dilation=d, padding=d) for d in dilations)
        self.conv1_weights, self.conv2_weights, self.conv3_weights = (
            nn.Parameter(torch.ones(channels)) for _ in range(3))
        self.gru1, self.gru2, self.gru3 = (
            nn.GRU(history, gru_hidden, batch_first=True) for _ in range(3))
        self.gru_weight1, self.gru_weight2, self.gru_weight3 = (
            nn.Parameter(torch.tensor(0.33)) for _ in range(3))
        self.rms_norm_gru_out = RMSNorm(gru_hidden)
        self.mlp = nn.Sequential(nn.Linear(gru_hidden, 256), nn.GELU(), nn.Linear(256, history))
        self.fc, self.fcc = nn.Linear(gru_hidden, 384), nn.Linear(gru_hidden, 384)
        if random_init:  # same architecture, no language pretraining (ablation)
            from transformers import GPT2Config
            gpt2 = GPT2Model(GPT2Config.from_pretrained(gpt_path, output_attentions=True,
                                                        output_hidden_states=True))
        else:
            gpt2 = GPT2Model.from_pretrained(gpt_path, output_attentions=True, output_hidden_states=True)
        gpt2.h = gpt2.h[:2]
        del gpt2.wte, gpt2.wpe, gpt2.ln_f  # LLM-UTP uses only the two blocks
        self.gpt2 = gpt2
        self.output_linear = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, recent):
        """recent [B,N,12] -> station state [B,N,768], forecast [B,N]."""
        rx1 = recent
        rx = self.f3(rx1)
        x1, x2 = F.relu(self.f1(recent)), F.relu(self.f2(recent))
        x = torch.stack((F.softmax(x1, -1) * x1, F.softmax(x2, -1) * x2), dim=-1).permute(0, 3, 1, 2)
        x = adaptive_fusion(self.feature_fusion_conv(x), self.weights) + rx
        xa = self.rms_norm_conv(self.f4(x)).unsqueeze(1)
        fused = [adaptive_fusion(F.relu(conv(xa)), w) + rx1
                 for conv, w in ((self.dilated_conv1, self.conv1_weights),
                                 (self.dilated_conv2, self.conv2_weights),
                                 (self.dilated_conv3, self.conv3_weights))]
        gru = (self.gru_weight1 * self.gru1(fused[0])[0] + self.gru_weight2 * self.gru2(fused[1])[0]
               + self.gru_weight3 * self.gru3(fused[2])[0]) + rx1
        mlp = self.mlp(self.rms_norm_gru_out(gru)) + gru
        h = torch.cat((self.fcc(rx1), self.fc(mlp)), dim=-1)
        for block in self.gpt2.h:
            out = block(h)
            h = out if torch.is_tensor(out) else out[0]
        return h, self.output_linear(h).squeeze(-1)
