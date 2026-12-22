"""Fit Fourier phases to an objective at a fixed spectral slope.

The amplitude spectrum of a ``MinimalNoiseGenerator`` follows 1/f^beta, which sets
the roughness of the image. The phases are free, so an optimiser can shape the
content while the slope stays where beta puts it.

The objective is any callable that maps an image tensor in [0, 1] of shape
(size, size) to a scalar tensor, larger meaning better. A similarity to a text
embedding, a classifier logit or a correlation with a target mask all fit.

    from fractalism.control.phase_optimizer import optimize_phases, beta_for_slope
    beta = beta_for_slope(size=224)(2.6)             # beta that yields slope 2.6
    gen, history = optimize_phases(my_objective, beta=beta, size=224, steps=150)
    image = gen().detach().cpu().numpy()

Requires torch.
"""
from __future__ import annotations

import numpy as np
import torch

from .spectral_generators import MinimalNoiseGenerator


def spectral_slope(image):
    """Slope of the radially averaged power spectrum on log-log axes, sign flipped.

    A 1/f^beta field returns a value near beta. Fewer than six usable radii return 0.
    """
    px = np.asarray(image, float)
    h, w = px.shape
    power = np.abs(np.fft.fftshift(np.fft.fft2(px - px.mean()))) ** 2
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
    maxr = min(cx, cy)
    rad = np.array([power[R == r].mean() for r in range(1, maxr)])
    v = rad > 0
    fr = np.arange(1, maxr)[v]
    return float(-np.polyfit(np.log(fr), np.log(rad[v]), 1)[0]) if v.sum() > 5 else 0.0


def slope_for_fd(fd, intercept=4.42, gain=-1.12):
    """Spectral slope that matches a box-counting FD.

    The default line (slope = 4.42 - 1.12 * FD) was fitted on the thresholded
    1/f stimuli of the pareidolia study. Pass another line for another image set.
    """
    return intercept + gain * float(fd)


def beta_for_slope(size=224, betas=None, draws=4, device=None):
    """Calibrate beta against the measured slope of generated images.

    The sigmoid threshold of the generator changes the measured slope, so the beta
    that produces a wanted slope is found empirically. Returns a function
    ``slope -> beta`` from a linear fit over ``betas``.
    """
    betas = np.linspace(2.2, 3.6, 8) if betas is None else np.asarray(betas, float)
    slopes = []
    for b in betas:
        with torch.no_grad():
            ims = [MinimalNoiseGenerator(size=size, init_beta=float(b)).to(device)().cpu().numpy()
                   for _ in range(draws)]
        slopes.append(np.mean([spectral_slope(im) for im in ims]))
    m, c = np.polyfit(slopes, betas, 1)
    return lambda slope: float(m * float(slope) + c)


def optimize_phases(objective, *, beta=2.5, size=224, steps=150, lr=0.02,
                    generator=None, device=None, seed=None):
    """Maximise ``objective(image)`` over the phases of a fixed-beta generator.

    objective  callable, image tensor (size, size) in [0, 1] -> scalar tensor.
    beta       spectral exponent, held constant during the fit.
    generator  an existing generator to continue from. A new
               ``MinimalNoiseGenerator`` is built when omitted.
    seed       seeds torch before the phases are drawn.

    Returns ``(generator, history)`` where history lists the objective per step.
    """
    if seed is not None:
        torch.manual_seed(int(seed))
    gen = generator if generator is not None else MinimalNoiseGenerator(size=size)
    gen = gen.to(device)
    gen.beta.data = torch.tensor(float(beta), device=gen.beta.device)
    gen.beta.requires_grad_(False)
    params = [p for p in gen.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history = []
    for _ in range(steps):
        score = objective(gen())
        opt.zero_grad()
        (-score).backward()
        opt.step()
        sched.step()
        history.append(float(score.item()))
    return gen, history


def mean_objective(objectives):
    """Average several objectives, for example one per model of an ensemble."""
    objectives = list(objectives)
    return lambda image: torch.stack([f(image) for f in objectives]).mean()
