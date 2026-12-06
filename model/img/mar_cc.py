from contextlib import contextmanager
from functools import partial

import torch
from torch import nn
import pytorch_lightning as L
import copy

import numpy as np

from model.model_utils import *
from model.mar import MAR, orders_from_seeds


@contextmanager
def seeded_dropout(enabled, seed, device):
    """Draw the trunk's dropout masks from a fixed seed.

    Exploring the autoregressive order reruns the transformer per candidate, so with dropout on, the
    masks would differ per candidate: best-of-k would partly be selecting lucky masks rather than a
    good order, and save_mem_mode could not reproduce the winner. Seeding identically per candidate
    makes dropout a controlled variable and keeps the wrapper deterministic. Only needed under
    save_mem_mode: without it every candidate keeps its graph and nothing is recomputed.
    """
    if not enabled:
        yield
        return
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed)
        yield


class MAR_IMG_CC(L.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        if isinstance(hparams, dict):
            self.hparams.update(hparams)
        else:
            self.hparams.update(vars(hparams))

        assert self.hparams.backbone_type == "vae", "MAR is only wired up for the VAE latent space"

        self.image_encoder = load_image_encoder(self.hparams.backbone_type, self.hparams.vit_backbone_size, device=self.device, use_ema=True)

        for param in self.image_encoder.parameters():
            param.requires_grad = False

        self.num_classes = self.hparams.num_classes if self.hparams.num_classes > 0 else 1000
        self.cfg_dropout_prob = self.hparams.cfg_dropout_prob  # for cfg

        self.mar = MAR(
            img_size=self.hparams.image_dims[0],
            vae_stride=8, # sd vae downsamples by 8, so patch_size 2 gives MAR's usual 16x16 grid of 16 dim tokens
            patch_size=self.hparams.patch_size,
            vae_embed_dim=4,
            encoder_embed_dim=self.hparams.embedding_dim,
            encoder_depth=self.hparams.num_transformer_blocks,
            encoder_num_heads=self.hparams.multiheaded_attention_heads,
            decoder_embed_dim=self.hparams.embedding_dim,
            decoder_depth=self.hparams.num_transformer_blocks,
            decoder_num_heads=self.hparams.multiheaded_attention_heads,
            mlp_ratio=self.hparams.ffn_dim_multiplier,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            class_num=self.num_classes,
            diffloss_d=self.hparams.mar_diffloss_d,
            diffloss_w=self.hparams.mar_diffloss_w,
            num_sampling_steps=str(self.hparams.mar_diffusion_sampling_steps),
            attn_dropout=self.hparams.mar_dropout,
            proj_dropout=self.hparams.mar_dropout,
        )

        if self.hparams.mar_xm_axis == "ar_order" and self.hparams.mar_dropout > 0 and self.hparams.xm_best_of_k > 1 and self.hparams.xm_save_mem_mode:
            # seeded_dropout only gives every candidate the same masks when a chunk holds one candidate:
            # chunked candidates are concatenated along the batch, which shifts each block's draws, so the
            # winner would not reproduce unless it happened to be the chunk's first candidate
            assert self.hparams.xm_chunk_bs_mult == 1, "--mar_xm_axis ar_order with dropout under --xm_save_mem_mode needs --xm_chunk_bs_mult 1"

        self.reset_image_encoder_decoder = False
        self.finished_warming_up = False

        if self.hparams.ema_model != 1.0: #NOTE need to add all learnable params here
            self.ema_mar = copy.deepcopy(self.mar)

            self.regular_model_submodules = [self.mar]
            self.ema_model_submodules = [self.ema_mar]

            check_model_ema_params(self)

    def forward(self, x, t, c=None, **kwargs): # the explored model here is the per-token diffusion loss head
        return self.mar.diffloss.net(x, t, c)


    def loss_calc_wrapper(self, model_forward, conditions, gt_samples, learning=True, rand_inputs=None, rand_seeds=None):
        # only the diffusion head is explored: the masked autoregressive transformer runs once outside of this,
        # so the whole wrapper is deterministic given (conditions, gt_samples, rand_inputs) as save_mem_mode requires
        t, z = conditions
        with torch.set_grad_enabled(learning):
            losses = self.mar.diffloss.losses(model_forward, gt_samples, z, t, noise=rand_inputs)
            return losses, None


    def loss_calc_wrapper_order(self, model_forward, conditions, gt_samples, learning=True, rand_inputs=None, rand_seeds=None, num_masked=None, cfg_drop_mask=None):
        # exploration over MAR's autoregressive order: each candidate reveals the tokens in a different
        # order, and since xm_chunked_best_of_k draws rand_inputs per candidate, in a different draw of
        # the diffusion head's noise as well. the timestep, mask ratio and cfg mask are shared across
        # candidates, so those are held fixed. the whole transformer is rerun per candidate and the loss
        # is reduced to one number per image before the min, matching the granularity of dit_cc.py. that
        # per image min is what keeps the noise honest here: it averages over every masked token, so
        # selecting a candidate barely shifts any individual token's noise, unlike the per token min in
        # loss_calc_wrapper where selecting on the noise directly biases the target being regressed to
        t, class_labels = conditions
        bsz = gt_samples.shape[0]
        mult = self.hparams.mar_diffusion_batch_mul
        latents = gt_samples[:, :self.mar.vae_embed_dim] # gt_samples is the latents tiled mult times along channels
        drop_latent_mask = torch.zeros(bsz, device=gt_samples.device)
        if cfg_drop_mask is not None:
            drop_latent_mask = cfg_drop_mask.repeat(bsz // cfg_drop_mask.shape[0]).float()

        with torch.set_grad_enabled(learning):
            orders = orders_from_seeds(rand_seeds, self.mar.seq_len)
            mask = torch.zeros(bsz, self.mar.seq_len, device=gt_samples.device)
            mask.scatter_(1, orders[:, :num_masked], 1.0)

            # num_masked is shared by the candidates of this step but redrawn per step, so it seeds
            # dropout without making the candidates differ
            with seeded_dropout(self.mar.training and self.hparams.mar_dropout > 0 and self.hparams.xm_save_mem_mode,
                                self.global_step * 1013 + self.global_rank * 7 + num_masked, latents.device):
                z, gt_tokens, __ = self.mar.forward_conditioning(latents, class_labels, drop_latent_mask=drop_latent_mask, mask=mask)

            selected = mask.bool()
            z = z[selected].reshape(bsz * num_masked, -1).repeat(mult, 1)
            gt_tokens = gt_tokens[selected].reshape(bsz * num_masked, -1).repeat(mult, 1)

            # each channel block of rand_inputs is an independent noise field, giving MAR's usual mult
            # draws per token; timesteps are likewise per (replica, token position)
            noise_blocks = rand_inputs.reshape(bsz, mult, self.mar.vae_embed_dim, *rand_inputs.shape[-2:])
            t_blocks = t.reshape(bsz, mult, self.mar.seq_len)
            noise = torch.cat([self.mar.patchify(noise_blocks[:, b])[selected].reshape(bsz * num_masked, -1) for b in range(mult)], dim=0)
            t_sel = torch.cat([t_blocks[:, b][selected].reshape(bsz * num_masked) for b in range(mult)], dim=0)

            losses = self.mar.diffloss.losses(model_forward, gt_tokens, z, t_sel, noise=noise)
            return losses.reshape(mult, bsz, num_masked).mean(dim=(0, 2)), None # one loss per image, so the min is per image


    def forward_loss_wrapper(self, x, phase="train"):
        class_labels = x['label']
        image_embeddings = x['latent'] if 'latent' in x else get_encoded_images(x['image'], self.hparams.backbone_type, self.image_encoder, sdxl_vae_standardization=True) # B, C, W, H
        learning = (phase == "train")
        bsz = image_embeddings.shape[0]

        # always pass a mask (zeros when not dropping) so fake_latent stays in the graph for DDP
        drop_latent_mask = torch.zeros(bsz, device=self.device)
        if learning and self.cfg_dropout_prob > 0:
            drop_latent_mask = (torch.rand(bsz, device=self.device) < self.cfg_dropout_prob).float()
        cfg_drop_mask = drop_latent_mask

        if self.hparams.mar_xm_axis == "ar_order":
            # mask ratio is the noise level here, so it is shared across candidates like the timestep is
            num_masked = int(np.ceil(self.mar.seq_len * self.mar.mask_ratio_generator.rvs(1)[0]))
            # one timestep per token position (not per masked slot) so a different order does not also
            # re-pair tokens with timesteps, which would explore a second latent by accident
            mult = self.hparams.mar_diffusion_batch_mul
            t = self.mar.diffloss.sample_timesteps(bsz * self.mar.seq_len * mult, self.device)
            # tile the latents along channels so xm_chunked_best_of_k draws mult independent noise fields per token
            tiled = image_embeddings.repeat(1, mult, 1, 1) if mult > 1 else image_embeddings
            loss, __ = xm_chunked_best_of_k(self.forward, self.loss_calc_wrapper_order, (t, class_labels), tiled, self.hparams.xm_best_of_k, self.hparams.xm_chunk_bs_mult, save_mem_mode=self.hparams.xm_save_mem_mode, debug_save_mem_mode=self.hparams.xm_debug_mode, not_training=not learning, num_masked=num_masked, cfg_drop_mask=cfg_drop_mask if learning else None)
            log_dict = {"loss": loss.mean()}

            def generate_fn_order():
                noise = torch.randn_like(image_embeddings[0].unsqueeze(0))
                samples = self.generate_samples(noise, class_labels[0].unsqueeze(0))
                return {'generated_image': samples[0], 'original_image': image_embeddings[0]}
            log_generated_samples(self, phase, log_dict, generate_fn_order)
            return log_dict

        with torch.set_grad_enabled(learning):
            z, gt_tokens, mask = self.mar.forward_conditioning(image_embeddings, class_labels, drop_latent_mask=drop_latent_mask)

        # keep only the masked tokens, which is where the loss lives. every sample masks the same number of
        # tokens (one mask rate per batch), so this stays a rectangular (B * num_masked) batch of tokens
        selected = mask.bool()
        num_masked = int(selected[0].sum())
        assert num_masked > 0 and bool((selected.sum(dim=-1) == num_masked).all()), "expected the same number of masked tokens per sample"
        mult = self.hparams.mar_diffusion_batch_mul
        z = z[selected].reshape(bsz * num_masked, -1).repeat(mult, 1)
        gt_tokens = gt_tokens[selected].reshape(bsz * num_masked, -1).repeat(mult, 1)

        # each token is its own little generative model here, so best-of-k explores the head's noise per token
        t = self.mar.diffloss.sample_timesteps(gt_tokens.shape[0], self.device)
        conditions = (t, z)
        loss, __ = xm_chunked_best_of_k(self.forward, self.loss_calc_wrapper, conditions, gt_tokens, self.hparams.xm_best_of_k, self.hparams.xm_chunk_bs_mult, save_mem_mode=self.hparams.xm_save_mem_mode, debug_save_mem_mode=self.hparams.xm_debug_mode, not_training=not learning)
        log_dict = {"loss": loss.mean()}

        def generate_fn():
            noise = torch.randn_like(image_embeddings[0].unsqueeze(0))
            samples = self.generate_samples(noise, class_labels[0].unsqueeze(0))
            return {'generated_image': samples[0], 'original_image': image_embeddings[0]}
        log_generated_samples(self, phase, log_dict, generate_fn)

        return log_dict

    def generate_samples(self, z, y, cfg_scale=None, use_ema=False): # z is only used for its batch size/device, MAR draws its own per token noise
        mar = self.ema_mar if use_ema else self.mar
        guided = bool(cfg_scale) and cfg_scale > 0.0
        return mar.sample_tokens(
            bsz=z.shape[0],
            device=z.device,
            num_iter=self.hparams.mar_num_iter,
            cfg=cfg_scale if guided else 1.0,
            labels=y,
            temperature=self.hparams.mar_temperature if not guided else 1.0, # MAR uses a lower temperature when unguided
        )

    def ema_update(self):
        update_ema_model(self.regular_model_submodules, self.ema_model_submodules, self.hparams.ema_model)
