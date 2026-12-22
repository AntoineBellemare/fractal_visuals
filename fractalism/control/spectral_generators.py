"""Differentiable fractal-noise generators in the Fourier domain.

Each generator holds a 1/f^beta amplitude envelope and learnable Fourier phases,
so the amplitude spectrum sets the roughness and the phases carry the content.
The output is a (size, size) tensor in [0, 1]. Requires torch.

  FractalNoiseGenerator      phases, amplitude modulation, beta, threshold
  MinimalNoiseGenerator      phases and beta
  AnisotropicNoiseGenerator  adds a learnable horizontal/vertical bias
  MultiscaleNoiseGenerator   one beta per low, mid and high band, with mix weights
  LoRANoiseGenerator         phases conditioned on an embedding through a low-rank adapter

Use ``fractalism.control.phase_optimizer.optimize_phases`` to fit the phases to an
objective at a fixed beta.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FractalNoiseGenerator(nn.Module):
    """Phases + amplitude modulation + spectral slope (beta) + threshold."""

    def __init__(self, size=224, init_beta=2.5, sigmoid_temp=12.0):
        super().__init__()
        self.size = size
        self.sigmoid_temp = sigmoid_temp
        self.phases = nn.Parameter(torch.randn(size, size // 2 + 1))
        self.log_amp_mod = nn.Parameter(torch.zeros(size, size // 2 + 1))
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        self.threshold = nn.Parameter(torch.tensor(0.0))
        fy = torch.fft.fftfreq(size)
        fx = torch.fft.rfftfreq(size)
        self.register_buffer("freq", torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(min=1e-8))

    def forward(self):
        envelope = self.freq ** (-self.beta / 2)
        envelope = envelope.clone()
        envelope[0, 0] = 0
        amplitudes = envelope * (1.0 + 0.3 * torch.tanh(self.log_amp_mod))
        coeffs = amplitudes * torch.exp(1j * self.phases)
        noise = torch.fft.irfft2(coeffs, s=(self.size, self.size))
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)
        return torch.sigmoid(self.sigmoid_temp * (noise - self.threshold))


class MinimalNoiseGenerator(nn.Module):
    """Phases + beta only - forces beta to carry more signal."""

    def __init__(self, size=224, init_beta=2.5, sigmoid_temp=12.0):
        super().__init__()
        self.size = size
        self.sigmoid_temp = sigmoid_temp
        self.phases = nn.Parameter(torch.randn(size, size // 2 + 1))
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        self.threshold = nn.Parameter(torch.tensor(0.0))
        fy = torch.fft.fftfreq(size)
        fx = torch.fft.rfftfreq(size)
        self.register_buffer("freq", torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(min=1e-8))

    def forward(self):
        envelope = self.freq ** (-self.beta / 2)
        envelope = envelope.clone()
        envelope[0, 0] = 0
        coeffs = envelope * torch.exp(1j * self.phases)
        noise = torch.fft.irfft2(coeffs, s=(self.size, self.size))
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)
        return torch.sigmoid(self.sigmoid_temp * (noise - self.threshold))


class AnisotropicNoiseGenerator(nn.Module):
    """Isotropic power-law base + learnable H/V envelope modulation (log_aspect)."""

    def __init__(self, size=224, init_beta=2.5, sigmoid_temp=12.0):
        super().__init__()
        self.size = size
        self.sigmoid_temp = sigmoid_temp
        self.phases = nn.Parameter(torch.randn(size, size // 2 + 1))
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        self.threshold = nn.Parameter(torch.tensor(0.0))
        self.log_aspect = nn.Parameter(torch.tensor(0.0))
        fy = torch.fft.fftfreq(size)
        fx = torch.fft.rfftfreq(size)
        freq = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(min=1e-8)
        self.register_buffer("freq", freq)
        aniso_mask = (fx[None, :] ** 2 - fy[:, None] ** 2) / (freq ** 2)
        aniso_mask[0, 0] = 0.0
        self.register_buffer("aniso_mask", aniso_mask)

    def forward(self):
        envelope = self.freq ** (-self.beta / 2)
        envelope = envelope * torch.exp(self.log_aspect.clamp(-1.5, 1.5) * self.aniso_mask)
        envelope = envelope.clone()
        envelope[0, 0] = 0
        coeffs = envelope * torch.exp(1j * self.phases)
        noise = torch.fft.irfft2(coeffs, s=(self.size, self.size))
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)
        return torch.sigmoid(self.sigmoid_temp * (noise - self.threshold))


class MultiscaleNoiseGenerator(nn.Module):
    """Separate beta for low/mid/high frequency bands + softmax mix weights."""

    def __init__(self, size=224, sigmoid_temp=12.0):
        super().__init__()
        self.size = size
        self.sigmoid_temp = sigmoid_temp
        self.phases = nn.Parameter(torch.randn(size, size // 2 + 1))
        self.beta_low = nn.Parameter(torch.tensor(2.5))
        self.beta_mid = nn.Parameter(torch.tensor(2.5))
        self.beta_high = nn.Parameter(torch.tensor(2.5))
        self.mix_logits = nn.Parameter(torch.zeros(3))
        self.threshold = nn.Parameter(torch.tensor(0.0))
        fy = torch.fft.fftfreq(size)
        fx = torch.fft.rfftfreq(size)
        freq = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(min=1e-8)
        self.register_buffer("freq", freq)
        self.register_buffer("mask_low", (freq < 0.15).float())
        self.register_buffer("mask_mid", ((freq >= 0.15) & (freq < 0.4)).float())
        self.register_buffer("mask_high", (freq >= 0.4).float())

    def forward(self):
        mix = F.softmax(self.mix_logits, dim=0)
        env_low = self.freq ** (-self.beta_low / 2) * self.mask_low
        env_mid = self.freq ** (-self.beta_mid / 2) * self.mask_mid
        env_high = self.freq ** (-self.beta_high / 2) * self.mask_high
        envelope = mix[0] * env_low + mix[1] * env_mid + mix[2] * env_high
        envelope = envelope.clone()
        envelope[0, 0] = 0
        coeffs = envelope * torch.exp(1j * self.phases)
        noise = torch.fft.irfft2(coeffs, s=(self.size, self.size))
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)
        return torch.sigmoid(self.sigmoid_temp * (noise - self.threshold))


class LoRANoiseGenerator(nn.Module):
    """Concept-conditional generator: embedding -> low-rank delta on the Fourier phases.

    At init (B=0) it produces the same noise as MinimalNoiseGenerator.
    """

    def __init__(self, size=64, rank=16, clip_dim=512, sigmoid_temp=10.0):
        super().__init__()
        self.size = size
        self.sigmoid_temp = sigmoid_temp
        h, w = size, size // 2 + 1
        self.phases_base = nn.Parameter(torch.randn(h, w) * 0.1)
        self.beta = nn.Parameter(torch.tensor(2.5))
        self.threshold = nn.Parameter(torch.tensor(0.0))
        self.lora_A = nn.Linear(clip_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, h * w, bias=False)
        nn.init.normal_(self.lora_A.weight, std=0.02)
        nn.init.zeros_(self.lora_B.weight)
        fy = torch.fft.fftfreq(size)
        fx = torch.fft.rfftfreq(size)
        self.register_buffer("freq", torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(min=1e-8))

    def forward(self, concept_emb):
        """concept_emb: (B, clip_dim) -> (B, size, size) in [0,1]."""
        B = concept_emb.shape[0]
        h, w = self.size, self.size // 2 + 1
        delta = self.lora_B(self.lora_A(concept_emb)).view(B, h, w)
        phases = self.phases_base.unsqueeze(0) + delta
        envelope = self.freq ** (-self.beta / 2)
        coeffs = envelope.unsqueeze(0) * torch.exp(1j * phases)
        noise = torch.fft.irfft2(coeffs, s=(self.size, self.size))
        mu = noise.mean(dim=(-2, -1), keepdim=True)
        sigma = noise.std(dim=(-2, -1), keepdim=True) + 1e-8
        noise = (noise - mu) / sigma
        return torch.sigmoid(self.sigmoid_temp * (noise - self.threshold))
