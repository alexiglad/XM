import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from model.flow.scheduler import NoiseScheduler


class MeanFlow:
    """MeanFlow (https://arxiv.org/abs/2505.13447): predict the average velocity over an interval
    rather than the instantaneous one, so sampling can take a single step.

    Time follows this repo's flow convention (t=0 is noise, t=1 is data), flipped relative to the
    paper. The model predicts u(x_t, t, r), the average velocity over [t, r] with r >= t, so that
    x_r = x_t + (r - t) * u and one step of generation is x_1 = x_0 + u(x_0, 0, 1). Differentiating
    (r - t) * u = int_t^r v dtau at fixed r gives the training target (paper Eq. 10)

        u_tgt = v(x_t, t) + (r - t) * du/dt,    du/dt = grad_x u . v + d_t u,

    where du/dt comes from a single JVP and u_tgt is stop-gradient'd. r == t reduces to flow matching.
    """

    def __init__(self, noise_scheduler: NoiseScheduler, flow_ratio, time_mu, time_sigma, adaptive_p, adaptive_c, inference_steps):
        self.noise_scheduler = noise_scheduler
        self.flow_ratio = flow_ratio  # fraction of samples trained with r != t (rest are plain flow matching)
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.adaptive_p = adaptive_p
        self.adaptive_c = adaptive_c
        self.inference_steps = inference_steps
        assert 0.0 <= adaptive_p <= 1.0, "adaptive_p > 1 makes the weighted loss non-monotonic in the error, which would break best-of-k selection"

    def sample_times(self, batch_size, device):
        """Sample the (t, r) interval endpoints. Must be called outside the Explorative Modeling
        exploration loop so every candidate shares the same interval (only the noise varies)."""
        # lognorm(mu, sigma) sampling from the paper, mapped into this repo's t=0 is noise convention
        pair = 1.0 - torch.sigmoid(self.time_mu + self.time_sigma * torch.randn(2, batch_size, device=device))
        t = torch.minimum(pair[0], pair[1])
        r = torch.maximum(pair[0], pair[1])
        r = torch.where(torch.rand(batch_size, device=device) < self.flow_ratio, r, t)  # r == t is the flow matching case
        return t, r

    def generate_noisy_samples(self, x_start, t, noise):
        return self.noise_scheduler.sample(t=t, samples=x_start, noise=noise)

    def training_losses(self, model, x_start, t, model_kwargs=None, noise=None, reduce_loss=True, r=None):
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = torch.randn_like(x_start, device=x_start.device)
        if r is None:
            r = t
        x_t, v_t = self.generate_noisy_samples(x_start, t, noise)

        def model_fn(x_in, t_in, r_in):
            return model(x_in, t_in, r=r_in, **model_kwargs)

        # tangents: dx/dt = v along the probability path, dt/dt = 1, and r is held fixed
        with sdpa_kernel(SDPBackend.MATH): # the flash/mem-efficient attention kernels have no forward-mode AD rule
            u_pred, du_dt = torch.func.jvp(model_fn, (x_t, t, r), (v_t, torch.ones_like(t), torch.zeros_like(r)))
        u_tgt = (v_t + expand_dims_like(r - t, v_t) * du_dt).detach()

        diff = u_pred - u_tgt
        per_sample = diff.reshape(diff.shape[0], -1).pow(2).mean(dim=1)
        # adaptive weighting (paper Sec 4.2); detached and monotonic in the error, so best-of-k picks the same candidate
        weight = 1.0 / (per_sample + self.adaptive_c).pow(self.adaptive_p)
        per_sample = weight.detach() * per_sample

        loss = per_sample.mean() if reduce_loss else per_sample
        return {'loss': loss}

    def p_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        timestep_start=0.0,
    ):
        x = noise
        model_kwargs = {} if model_kwargs is None else model_kwargs
        num_steps = max(1, self.inference_steps)
        time_grid = torch.linspace(timestep_start, 1.0, num_steps + 1, device=noise.device)
        for i in range(num_steps):
            t = time_grid[i].expand(x.shape[0])
            r = time_grid[i + 1].expand(x.shape[0])
            x = x + (r - t).reshape(-1, *([1] * (x.ndim - 1))) * model(x, t, r=r, **model_kwargs)
        return x


def expand_dims_like(x, target):
    return x.reshape(-1, *([1] * (target.ndim - 1)))
