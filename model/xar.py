import torch
import torch.nn as nn

from model.mar import MAR

# XAR: masked autoregressive generation with a plain per-token regression head instead of MAR's
# diffusion loss. Regressing a continuous token directly fits the mean of its valid values, which
# blurs modes, so this is exactly the case Explorative Modeling is meant to fix. Since a deterministic
# regressor has no latent of its own to search over, the head is conditioned on a continuous noise
# vector per token, and exploration searches that noise. The latent only conditions the prediction and
# never defines the target, so unlike exploring a diffusion head's noise (see model/img/mar_cc.py)
# selecting on it cannot bias what the model regresses toward.


class LatentRegressionHead(nn.Module):
    """Predicts a token directly from the AR features conditioned on a continuous latent."""
    def __init__(self, z_channels, target_channels, width, depth, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.latent_proj = nn.Linear(latent_dim, z_channels)

        layers, d = [], z_channels
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width, eps=1e-6), nn.SiLU()]
            d = width
        layers += [nn.Linear(d, target_channels)]
        self.net = nn.Sequential(*layers)
        self.initialize_weights()

    def initialize_weights(self):
        # MAR builds its heads after MAR.initialize_weights has already run, so a head has to init
        # itself. matches SimpleMLPAdaLN: xavier everywhere, and a zeroed output layer so the head
        # starts at the mean prediction instead of injecting random tokens on the first steps
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        nn.init.constant_(self.net[-1].weight, 0)
        nn.init.constant_(self.net[-1].bias, 0)

    def forward(self, z, latent):
        return self.net(z + self.latent_proj(latent))


class XAR(MAR):
    """MAR's trunk with the diffusion loss head swapped for a latent conditioned regressor."""
    def __init__(self, head_width=1024, head_depth=3, **kwargs):
        super().__init__(build_diffloss=False, **kwargs)
        self.head = LatentRegressionHead(
            z_channels=self.decoder_pos_embed_learned.shape[-1],
            target_channels=self.token_embed_dim,
            width=head_width,
            depth=head_depth,
            latent_dim=self.token_embed_dim,
        )

    def predict_tokens(self, z, temperature, cfg): # called by MAR.sample_tokens
        # at inference the latent is drawn from its prior, the same N(0, I) exploration searches over.
        # under cfg z is the cond/uncond concat, so both halves have to share a latent, otherwise the
        # guided difference would carry an unrelated latent difference too (as in DiffLoss.sample)
        bsz = z.shape[0] // 2 if cfg != 1.0 else z.shape[0]
        latent = torch.randn(bsz, self.head.latent_dim, device=z.device) * temperature
        if cfg != 1.0:
            latent = torch.cat([latent, latent], dim=0)
        pred = self.head(z, latent)
        if cfg != 1.0:
            cond, uncond = pred.chunk(2, dim=0)
            pred = torch.cat([uncond + cfg * (cond - uncond)] * 2, dim=0)
        return pred
