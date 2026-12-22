"""Spectral generators and the fixed-slope phase optimiser (needs torch)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fractalism.control import spectral_generators as sg  # noqa: E402
from fractalism.control.phase_optimizer import (  # noqa: E402
    beta_for_slope, mean_objective, optimize_phases, slope_for_fd, spectral_slope)


@pytest.mark.parametrize("cls", [sg.FractalNoiseGenerator, sg.MinimalNoiseGenerator,
                                 sg.AnisotropicNoiseGenerator, sg.MultiscaleNoiseGenerator])
def test_generators_return_unit_range(cls):
    torch.manual_seed(0)
    img = cls(size=64)().detach()
    assert img.shape == (64, 64)
    assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0


def test_lora_generator_batches():
    torch.manual_seed(0)
    out = sg.LoRANoiseGenerator(size=32, rank=4, clip_dim=8)(torch.randn(3, 8))
    assert out.shape == (3, 32, 32)


def test_slope_follows_beta():
    torch.manual_seed(0)
    slopes = [spectral_slope(sg.MinimalNoiseGenerator(size=128, init_beta=b)().detach().numpy())
              for b in (2.2, 2.9, 3.6)]
    assert slopes[0] < slopes[1] < slopes[2]


def test_beta_calibration_is_increasing():
    torch.manual_seed(0)
    f = beta_for_slope(size=64, betas=[2.2, 2.9, 3.6], draws=2)
    assert f(2.0) < f(3.0)
    assert slope_for_fd(1.2) > slope_for_fd(1.8)


def test_optimiser_raises_objective_at_fixed_beta():
    size = 64
    yy, xx = np.mgrid[:size, :size]
    disc = ((yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 4) ** 2).astype("float32")
    target = torch.tensor(disc - disc.mean())

    def objective(img):
        z = img - img.mean()
        return (z * target).sum() / (z.norm() * target.norm() + 1e-8)

    gen, hist = optimize_phases(mean_objective([objective, objective]),
                                beta=2.8, size=size, steps=60, lr=0.05, seed=1)
    assert hist[-1] > hist[0] + 0.2
    assert float(gen.beta) == pytest.approx(2.8)
    assert not gen.beta.requires_grad
