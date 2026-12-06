import torch
from torch import nn
import pytorch_lightning as L
import copy

from model.model_utils import *
from model.flow import create_mean_flow

class MeanFlow_IMG_CC(L.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        if isinstance(hparams, dict):
            self.hparams.update(hparams)
        else:
            self.hparams.update(vars(hparams))

        assert not self.hparams.learn_sigma, "MeanFlow predicts an average velocity, so it does not support --learn_sigma"

        self.image_encoder = load_image_encoder(self.hparams.backbone_type, self.hparams.vit_backbone_size, device=self.device, use_ema=True)

        for param in self.image_encoder.parameters():
            param.requires_grad = False

        self.num_classes = self.hparams.num_classes if self.hparams.num_classes > 0 else 1000
        self.cfg_dropout_prob = self.hparams.cfg_dropout_prob  # for cfg

        self.diffusion_transformer = setup_diffusion_transformer(self.hparams)

        self.label_embedder = LabelEmbedder(
            num_classes=self.num_classes,
            hidden_size=self.hparams.embedding_dim,
            dropout_prob=self.cfg_dropout_prob
        )
        nn.init.normal_(self.label_embedder.embedding_table.weight, std=0.02) # based on dit paper

        self.diffusion = create_mean_flow(
            flow_ratio=self.hparams.meanflow_ratio,
            time_mu=self.hparams.meanflow_time_mu,
            time_sigma=self.hparams.meanflow_time_sigma,
            adaptive_p=self.hparams.meanflow_adaptive_p,
            adaptive_c=self.hparams.meanflow_adaptive_c,
            inference_steps=self.hparams.meanflow_inference_steps,
        )

        self.reset_image_encoder_decoder = False
        self.finished_warming_up = False

        if self.hparams.ema_model != 1.0: #NOTE need to add all learnable params here
            self.ema_diffusion_transformer = copy.deepcopy(self.diffusion_transformer)
            self.ema_label_embedder = copy.deepcopy(self.label_embedder)

            self.regular_model_submodules = [self.diffusion_transformer, self.label_embedder]
            self.ema_model_submodules = [self.ema_diffusion_transformer, self.ema_label_embedder]

            check_model_ema_params(self)

    def forward(self, x, t, r=None, y=None, learning=False, use_ema=False, force_drop_ids=None, **kwargs): # y is the class labels
        label_embedder = self.ema_label_embedder if use_ema else self.label_embedder
        diffusion_transformer = self.ema_diffusion_transformer if use_ema else self.diffusion_transformer

        class_embeddings = label_embedder(y, learning, force_drop_ids=force_drop_ids) # B, D
        if t.ndim == 0:
            t = t.unsqueeze(0)
        return diffusion_transformer(x, t, y=class_embeddings, r=r) # B, C, W, H


    def loss_calc_wrapper(self, model_forward, conditions, gt_samples, learning=True, rand_inputs=None, rand_seeds=None, cfg_drop_mask=None):
        # CFG dropout: tile the per-sample cfg_drop_mask across candidates (see the CFG nuance NOTE in xm_chunked_best_of_k)
        # always pass force_drop_ids (even all-zero) so LabelEmbedder doesnt re-sample dropout internally with a different decision
        force_drop_ids = None
        if cfg_drop_mask is not None:
            chunk_mult = conditions[2].shape[0] // cfg_drop_mask.shape[0]
            force_drop_ids = cfg_drop_mask.repeat(chunk_mult).long()

        with torch.set_grad_enabled(learning):
            model_kwargs=dict(y=conditions[2], learning=learning, force_drop_ids=force_drop_ids)
            terms = self.diffusion.training_losses(model_forward, gt_samples, conditions[0], model_kwargs, noise=rand_inputs, reduce_loss=False, r=conditions[1])
            return terms['loss'], None # return tuple here since thats what xm_chunked_best_of_k expects


    def forward_loss_wrapper(self, x, phase="train"):
        class_labels = x['label']
        image_embeddings = x['latent'] if 'latent' in x else get_encoded_images(x['image'], self.hparams.backbone_type, self.image_encoder, sdxl_vae_standardization=True) # B, C, W, H
        learning = (phase == "train")

        t, r = self.diffusion.sample_times(image_embeddings.shape[0], image_embeddings.device) # shared across explored candidates, only the noise varies

        cfg_drop_mask = None
        if learning and self.cfg_dropout_prob > 0:
            cfg_drop_mask = torch.rand(image_embeddings.shape[0], device=self.device) < self.cfg_dropout_prob

        conditions = (t, r, class_labels)
        loss, __ = xm_chunked_best_of_k(self.forward, self.loss_calc_wrapper, conditions, image_embeddings, self.hparams.xm_best_of_k, self.hparams.xm_chunk_bs_mult, save_mem_mode=self.hparams.xm_save_mem_mode, debug_save_mem_mode=self.hparams.xm_debug_mode, not_training=not learning, cfg_drop_mask=cfg_drop_mask)
        log_dict = {"loss": loss.mean()}

        def generate_fn():
            z = torch.randn_like(image_embeddings[0].unsqueeze(0))
            samples = self.generate_samples(z, class_labels[0].unsqueeze(0))
            return {'generated_image': samples[0], 'original_image': image_embeddings[0]}
        log_generated_samples(self, phase, log_dict, generate_fn)

        return log_dict

    def generate_samples(self, z, y, cfg_scale=None, use_ema=False):
        def model_fn(x, t, r=None, y=y):
            if cfg_scale and cfg_scale > 0.0:
                out_c = self.forward(x, t, r=r, y=y, learning=False, use_ema=use_ema)
                out_u = self.forward(x, t, r=r, y=y, learning=False, use_ema=use_ema, force_drop_ids=torch.ones_like(y))
                return out_u + cfg_scale * (out_c - out_u)
            return self.forward(x, t, r=r, y=y, learning=False, use_ema=use_ema)
        return self.diffusion.p_sample_loop(model_fn, z.shape, z, clip_denoised=False, model_kwargs=dict(y=y), device=z.device, progress=False)

    def ema_update(self):
        update_ema_model(self.regular_model_submodules, self.ema_model_submodules, self.hparams.ema_model)
