from functools import partial

import torch
from torch import nn
import pytorch_lightning as L
import copy

from model.model_utils import *
from model.xar import XAR

class XAR_IMG_CC(L.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        if isinstance(hparams, dict):
            self.hparams.update(hparams)
        else:
            self.hparams.update(vars(hparams))

        assert self.hparams.backbone_type == "vae", "XAR is only wired up for the VAE latent space"

        self.image_encoder = load_image_encoder(self.hparams.backbone_type, self.hparams.vit_backbone_size, device=self.device, use_ema=True)

        for param in self.image_encoder.parameters():
            param.requires_grad = False

        self.num_classes = self.hparams.num_classes if self.hparams.num_classes > 0 else 1000
        self.cfg_dropout_prob = self.hparams.cfg_dropout_prob  # for cfg

        self.xar = XAR(
            img_size=self.hparams.image_dims[0],
            vae_stride=8, # sd vae downsamples by 8, so patch_size 2 gives a 16x16 grid of 16 dim tokens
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
            attn_dropout=self.hparams.mar_dropout,
            proj_dropout=self.hparams.mar_dropout,
            head_width=self.hparams.xar_head_width,
            head_depth=self.hparams.xar_head_depth,
        )

        self.reset_image_encoder_decoder = False
        self.finished_warming_up = False

        if self.hparams.ema_model != 1.0: #NOTE need to add all learnable params here
            self.ema_xar = copy.deepcopy(self.xar)

            self.regular_model_submodules = [self.xar]
            self.ema_model_submodules = [self.ema_xar]

            check_model_ema_params(self)

    def forward(self, z, latent, **kwargs): # the explored model here is the per token regression head
        return self.xar.head(z, latent)


    def loss_calc_wrapper(self, model_forward, conditions, gt_samples, learning=True, rand_inputs=None, rand_seeds=None):
        # only the regression head is explored: the masked autoregressive transformer runs once outside,
        # so this is deterministic given (conditions, gt_samples, rand_inputs) as save_mem_mode requires.
        # the min is taken PER TOKEN, which is where the multimodality lives: each token picks the latent
        # that best explains it. safe here because the latent only conditions the prediction and never
        # defines the target (contrast model/img/mar_cc.py, where the explored noise IS the target)
        z = conditions
        with torch.set_grad_enabled(learning):
            losses = (model_forward(z, rand_inputs) - gt_samples).pow(2).mean(dim=-1)
            return losses, None


    def forward_loss_wrapper(self, x, phase="train"):
        class_labels = x['label']
        image_embeddings = x['latent'] if 'latent' in x else get_encoded_images(x['image'], self.hparams.backbone_type, self.image_encoder, sdxl_vae_standardization=True) # B, C, W, H
        learning = (phase == "train")
        bsz = image_embeddings.shape[0]

        # always pass a mask (zeros when not dropping) so fake_latent stays in the graph for DDP
        drop_latent_mask = torch.zeros(bsz, device=self.device)
        if learning and self.cfg_dropout_prob > 0:
            drop_latent_mask = (torch.rand(bsz, device=self.device) < self.cfg_dropout_prob).float()

        with torch.set_grad_enabled(learning):
            z, gt_tokens, mask = self.xar.forward_conditioning(image_embeddings, class_labels, drop_latent_mask=drop_latent_mask)

        selected = mask.bool()
        num_masked = int(selected[0].sum())
        assert num_masked > 0 and bool((selected.sum(dim=-1) == num_masked).all()), "expected the same number of masked tokens per sample"
        z_sel = z[selected].reshape(bsz * num_masked, -1)
        tgt_sel = gt_tokens[selected].reshape(bsz * num_masked, -1)

        # gt_samples is the masked tokens, so rand_inputs is exactly one latent per token and the
        # selection unit is the token rather than the image
        loss, __ = xm_chunked_best_of_k(self.forward, self.loss_calc_wrapper, z_sel, tgt_sel, self.hparams.xm_best_of_k, self.hparams.xm_chunk_bs_mult, save_mem_mode=self.hparams.xm_save_mem_mode, debug_save_mem_mode=self.hparams.xm_debug_mode, not_training=not learning)
        log_dict = {"loss": loss.mean()}

        def generate_fn():
            noise = torch.randn_like(image_embeddings[0].unsqueeze(0))
            samples = self.generate_samples(noise, class_labels[0].unsqueeze(0))
            return {'generated_image': samples[0], 'original_image': image_embeddings[0]}
        log_generated_samples(self, phase, log_dict, generate_fn)

        return log_dict

    def generate_samples(self, z, y, cfg_scale=None, use_ema=False): # z is only used for its batch size/device, XAR draws its own per token latent
        xar = self.ema_xar if use_ema else self.xar
        guided = bool(cfg_scale) and cfg_scale > 0.0
        return xar.sample_tokens(
            bsz=z.shape[0],
            device=z.device,
            num_iter=self.hparams.mar_num_iter,
            cfg=cfg_scale if guided else 1.0,
            labels=y,
            temperature=self.hparams.mar_temperature if not guided else 1.0,
        )

    def ema_update(self):
        update_ema_model(self.regular_model_submodules, self.ema_model_submodules, self.hparams.ema_model)
