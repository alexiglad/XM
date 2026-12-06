### COMPUTE INFO ###
#SBATCH --array=0
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
# #SBATCH --exclusive

### PREEMPT/REQUEUE SUPPORT ###
#SBATCH --signal=SIGUSR1@90
# SIGUSR1 (not SIGTERM) is what pytorch lightning binds its checkpoint-and-requeue handler to;
# on SIGTERM it only shuts down gracefully and writes nothing, so a preemption would cost a full
# checkpoint interval. the saved file lands under the trainer default_root_dir/preempts.
#SBATCH --requeue
#SBATCH --open-mode=append

### LOG INFO ###
#SBATCH --job-name=xm_mar-cc
#SBATCH --output=logs/slurm/img/%x_%A-%a.log
mkdir -p logs/slurm/img/
command -v module &>/dev/null && module purge

best_of_k=(1 2 3 5)
#NOTE need to tune xm_chunk_bs_mult
#NOTE exploration here is over the per token diffusion loss noise, so only the small diffusion head is rerun per candidate
#NOTE the diffusion head is trained on the full 1000 step schedule and its learned variance is only calibrated for it,
#NOTE so early in training respacing down to MARs default 100 sampling steps blows the sampled latents up (std ~160 vs ~0.87 for real);
#NOTE 500 steps reproduces the real latent distribution, at ~60 min per 10k sample FID eval, hence the every 10 epoch cadence

${SLURM_ARRAY_TASK_ID:+srun } python train_model.py \
--model_name "mar" \
--model_size "vit_small" \
--run_name_hparams "img=image_dims,ps=patch_size,enc=backbone_type,xm_k=xm_best_of_k,prec=bf16m" \
--modality "IMG" \
\
--xm_best_of_k ${best_of_k[${SLURM_ARRAY_TASK_ID}]} \
--xm_chunk_bs_mult 1 \
--xm_save_mem_mode \
\
--mar_diffloss_d 3 \
--mar_diffloss_w 1024 \
--mar_diffusion_batch_mul 4 \
--mar_num_iter 64 \
--mar_diffusion_sampling_steps 500 \
--mar_temperature 0.95 \
\
--patch_size 2 \
--image_task "class_conditional" \
--num_classes 1000 \
--cfg_dropout_prob 0.1 \
--log_image_every_n_steps 10000 \
--check_val_every_n_epoch 2 \
--ema_model 0.9999 \
--run_online_evaluation \
--run_online_fid_eval_every_n_epochs 10 \
--online_fid_eval_num_samples 10000 \
--online_fid_cfg_scales 0.0 \
\
--gpus "-1" \
\
--peak_learning_rate 0.0001 \
--batch_size_per_device 256 \
--effective_batch_size 256 \
--gradient_clip_val 1.0 \
\
--weight_decay 0.02 \
--beta2 0.95 \
--min_lr_scale 10 \
--max_steps 400000 \
--max_scheduling_steps 1000000 \
--warm_up_steps 10000 \
\
--backbone_type "vae" \
--use_cached_img_latents \
--cached_img_latents_dir "$HF_HOME/cached_latents/imagenet" \
--dataset_name "imagenet" \
--num_workers_per_device 12 \
--image_dims 256 256 \
\
--wandb_project "xm_img" \
\
--log_model_archi \
--log_gradients \
--log_every_n_steps 50 \
\
--set_matmul_precision "medium" \
--float_precision "bf16-mixed" \
--wandb_watch \
${SLURM_ARRAY_TASK_ID:+--is_slurm_run}
