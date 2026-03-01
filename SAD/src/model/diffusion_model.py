import os

import numpy as np
import pandas as pd
import torch
import torchvision
from omegaconf import DictConfig
from pytorch_lightning import LightningModule
from diffusers import UNet2DConditionModel, DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler
from transformers import BertModel
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from torch.utils.checkpoint import checkpoint
from src.tool.save_inference import flatten_expression_batch, save_to_single_file


class DiffusionModel(LightningModule):
    def __init__(self, model_config: DictConfig, **kwargs):
        super().__init__()

        self.config = model_config
        self.epoch = 0
        self.save_hyperparameters(self.config)

        self.text_encoder = BertModel.from_pretrained(self.config.text_encoder)
        for param in self.text_encoder.parameters():
            param.requires_grad = self.config.train_text_encoder

        self.unet = UNet2DConditionModel(
            sample_size=self.config.sample_size,
            in_channels=self.config.in_channel,
            out_channels=self.config.out_channel,
            cross_attention_dim=self.config.cross_attention_dim,
            layers_per_block=self.config.layers_per_block,
            block_out_channels=self.config.block_out_channels,
            down_block_types=self.config.down_block_types,
            up_block_types=self.config.up_block_types,
            norm_num_groups=self.config.norm_num_groups,
            time_embedding_type=self.config.time_embedding_type,
        )

        if self.config.use_gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()

        self.scheduler = None

        self.ddpm_scheduler = DDPMScheduler(
            num_train_timesteps=self.config.ddpm_timesteps,
            beta_schedule="linear",
            prediction_type="epsilon"
        )

        self.ddim_scheduler = DDIMScheduler(
            num_train_timesteps=self.config.ddpm_timesteps,
            beta_schedule="linear",
            prediction_type="epsilon",
            clip_sample=False,
            set_alpha_to_one=False
        )

        self.dpm_scheduler = DPMSolverMultistepScheduler(
            num_train_timesteps=self.config.ddpm_timesteps,
            beta_schedule="linear",
            algorithm_type="dpmsolver++",
            solver_order=2,
            prediction_type="epsilon",
            thresholding=False
        )

        self.map_csv = pd.read_csv(self.config.map_path)
        self.result_path = self.config.result_path

    def unmask_forward(self, noisy_genes, timesteps, text_emb, text_mask):

        return self.unet(
            noisy_genes,
            timesteps,
            encoder_hidden_states=text_emb,
            encoder_attention_mask=text_mask
        ).sample

    def training_step(self, batch, batch_idx, fabric):
        genes = fabric.to_device(batch["gene_matrix"])
        input_ids = fabric.to_device(batch["text_input_ids"])
        attention_mask = fabric.to_device(batch["text_attention_mask"])

        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_emb = text_outputs.last_hidden_state

        noise = torch.randn_like(genes)

        timesteps = torch.randint(
            0,
            self.ddpm_scheduler.config.num_train_timesteps,
            (genes.shape[0],),
            device=fabric.device
        )

        noisy_genes = self.ddpm_scheduler.add_noise(genes, noise, timesteps)

        pred_noise = self.unmask_forward(noisy_genes, timesteps, text_emb, attention_mask)

        return F.mse_loss(pred_noise, noise)

    def validation_step(self, batch, batch_idx, fabric, stage="test", solver="repaint_ddim"):

        if solver == "inpaint_repaint":
            filled_genes = self.repaint_ddim_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "inpaint_ddnm":
            filled_genes = self.inpaint_ddnm_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "inpaint_dps":
            filled_genes = self.inpaint_dps_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "inpaint_spgd":
            filled_genes = self.inpaint_spgd_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "inpaint_ddim":
            filled_genes = self.inpaint_ddim_inference(
                fabric,
                batch["gene_matrix"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )

        total_mse = 0.0
        total_pcc = 0.0
        total_cossim = 0.0
        for i in range(batch["gene_matrix"].shape[0]):

            mask = batch["gene_mask"][i] < 0.5
            pred = filled_genes[i][mask].view(-1)
            target = batch["gene_matrix"][i][mask].view(-1)

            mse = F.mse_loss(pred, target).item()
            total_mse += mse

            if pred.nelement() > 1:
                std_pred, std_target = torch.std(pred), torch.std(target)
                if std_pred > 1e-8 and std_target > 1e-8:
                    cov = torch.mean((pred - torch.mean(pred)) * (target - torch.mean(target)))
                    pcc = cov / (std_pred * std_target)
                    total_pcc += pcc.item()


            if torch.norm(pred) > 1e-8 and torch.norm(target) > 1e-8:
                pred_normalized = pred / torch.norm(pred)
                target_normalized = target / torch.norm(target)
                cossim = torch.dot(pred_normalized, target_normalized).item()
                total_cossim += cossim

        count = batch["gene_matrix"].shape[0]
        total_mse /= count
        total_pcc /= count
        total_cossim /= count

        total_ssim = 0.0
        for i in range(batch["gene_matrix"].shape[0]):
            img1 = filled_genes[i:i + 1]
            img2 = batch["gene_matrix"][i:i + 1]

            min_val = min(torch.min(img1).item(), torch.min(img2).item())
            max_val = max(torch.max(img1).item(), torch.max(img2).item())
            data_range = max_val - min_val

            if data_range < 1e-6:
                data_range = 1.0

            ssim_val = ssim(img1, img2, data_range=data_range)
            total_ssim += ssim_val.item()
        total_ssim /= batch["gene_matrix"].shape[0]

        if batch_idx == 0:
            self.save_visualization(
                batch["gene_matrix"],
                batch["gene_mask"],
                filled_genes,
                batch_idx,
                stage
            )

        indices = batch['indices']
        filled_genes_gathered = fabric.all_gather(filled_genes)
        indices_gathered = fabric.all_gather(indices)

        if fabric.global_rank == 0:

            filled_genes_flat = filled_genes_gathered.flatten(start_dim=0, end_dim=1)
            indices_flat = indices_gathered.flatten()

            sorted_indices = torch.argsort(indices_flat)
            sorted_genes = filled_genes_flat[sorted_indices]



        return {
            "mse": total_mse,
            "pcc": total_pcc,
            "cossim": total_cossim,
            "ssim": total_ssim,
        }

    def save_visualization(self, original, mask, filled, batch_idx, stage="test"):

        os.makedirs(f"visual/{stage}", exist_ok=True)

        idx = 0
        orig_img = original[idx].squeeze().cpu()
        masked_img = (original * mask)[idx].squeeze().cpu()
        filled_img = filled[idx].squeeze().cpu()

        def normalize(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-8)

        orig_img = normalize(orig_img)
        masked_img = normalize(masked_img)
        filled_img = normalize(filled_img)

        combined = torch.cat([orig_img, masked_img, filled_img], dim=1)

        combined = combined.unsqueeze(0)

        filename = f"visual/{stage}/{self.epoch}_{batch_idx}.png"
        self.epoch = self.epoch + 1
        torchvision.utils.save_image(combined.cpu().float(), filename)
        print(f"Saved Visualization to {filename}")


    def save_results(self, gene_matrix, id=0):

        os.makedirs(self.result_path, exist_ok=True)
        gene_matrix = torch.clamp(gene_matrix, min=-1, max=1)
        gene_matrix = (gene_matrix + 1.) * 3.
        gene_matrix = gene_matrix.squeeze(1).cpu().numpy().astype(np.float32)
        flat_batch = flatten_expression_batch(gene_matrix, self.map_csv)
        file_name = f"cell_{self.config.test_data_name}_{self.config.solver_type}.npy"
        save_to_single_file(flat_batch, file_path=os.path.join(self.result_path, file_name))
        print(f"✓已将 {gene_matrix.shape[0]} 个 batch 追加到 '{file_name}'")


    def inpaint_ddnm_inference(self, fabric, original, mask, text_ids, text_attn):
        device = fabric.device
        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        text_ids = fabric.to_device(text_ids)
        text_attn = fabric.to_device(text_attn)
        self.eval()

        scheduler = self.ddim_scheduler
        scheduler.set_timesteps(self.config.ddim_timesteps)
        timesteps = scheduler.timesteps.to(device)

        A_dagger = mask.clone()
        A_dagger_A = A_dagger * mask

        with torch.no_grad():
            text_outputs = self.text_encoder(
                input_ids=text_ids,
                attention_mask=text_attn
            )
            text_emb = text_outputs.last_hidden_state

        x_t = torch.randn_like(original, device=device)

        with torch.inference_mode():
            for i, t in enumerate(timesteps):

                noise_pred = self.unet(
                    x_t,
                    t.expand(x_t.size(0)),
                    encoder_hidden_states=text_emb,
                    encoder_attention_mask=text_attn
                ).sample

                alpha_bar_t = self.ddim_scheduler.alphas_cumprod[t]

                alpha_bar_t = torch.clamp(alpha_bar_t, min=1e-6)

                x0_t = (x_t - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)

                x0_t_hat = A_dagger * original + (1 - A_dagger_A) * x0_t

                recalc_noise = (x_t - torch.sqrt(alpha_bar_t) * x0_t_hat) / torch.sqrt(1 - alpha_bar_t)


                prev_t = timesteps[i + 1] if i < len(timesteps) - 1 else torch.tensor(0, device=device)

                alpha_bar_prev = (
                    self.ddim_scheduler.alphas_cumprod[prev_t]
                    if prev_t > 0
                    else torch.tensor(1.0, device=device)
                )
                alpha_bar_prev = torch.clamp(alpha_bar_prev, min=1e-6)

                coef1 = torch.sqrt(alpha_bar_prev)
                coef2 = torch.sqrt(1 - alpha_bar_prev)
                x_t = coef1 * x0_t_hat + coef2 * recalc_noise

        return x_t

    def inpaint_dps_inference(self, fabric, original, mask, text_ids, text_attn):

        device = fabric.device
        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        text_ids = fabric.to_device(text_ids)
        text_attn = fabric.to_device(text_attn)
        self.eval()

        scheduler = self.ddim_scheduler
        scheduler.set_timesteps(self.config.ddim_timesteps)
        alphas_cumprod = scheduler.alphas_cumprod.to(device)
        timesteps = scheduler.timesteps.to(device)
        jump_length = self.config.ddpm_timesteps // self.config.ddim_timesteps

        with torch.no_grad():
            text_outputs = self.text_encoder(text_ids, attention_mask=text_attn)
            text_emb = text_outputs.last_hidden_state

        x_t = torch.randn_like(original, device=device)
        known_region = mask * original

        with torch.no_grad():
            for i, t in enumerate(timesteps):

                with torch.no_grad():
                    noise_pred = self.unet(
                        x_t,
                        t.expand(x_t.size(0)),
                        encoder_hidden_states=text_emb,
                        encoder_attention_mask=text_attn
                    ).sample

                alpha_bar_t = alphas_cumprod[t]
                hat_x_0 = (x_t - (1 - alpha_bar_t).sqrt() * noise_pred) / (alpha_bar_t.sqrt() + 1e-8)

                with torch.enable_grad():

                    x_t_grad = x_t.detach().requires_grad_(True)
                    hat_x0_grad = (x_t_grad - (1 - alpha_bar_t).sqrt() * noise_pred) / (alpha_bar_t.sqrt() + 1e-8)
                    residual_grad = known_region - mask * hat_x0_grad
                    loss_grad = torch.norm(residual_grad, p=2) ** 2
                    grad = torch.autograd.grad(loss_grad, x_t_grad)[0]
                    grad.detach_()

                t_prev = max(t - jump_length, 0)
                alpha_bar_prev = alphas_cumprod[t_prev]
                x_prev_uncond = (alpha_bar_prev.sqrt() * hat_x_0 +
                                 (1 - alpha_bar_prev).sqrt() * noise_pred)

                residual_norm = torch.norm(known_region - mask * hat_x_0, p=2)
                zeta = 0.5 / (residual_norm + 1e-8)
                x_prev = x_prev_uncond - zeta * grad

                x_t = x_prev  #

        return x_t

    def inpaint_spgd_inference(self, fabric, original, mask, text_ids, text_attn):
        device = fabric.device
        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        text_ids = fabric.to_device(text_ids)
        text_attn = fabric.to_device(text_attn)
        self.eval()

        N = 5
        zeta = 2.5
        beta = 0.95
        eps = 1e-8

        scheduler = self.ddim_scheduler
        scheduler.set_timesteps(self.config.ddim_timesteps)
        timesteps = scheduler.timesteps.to(device)
        jump_length = self.config.ddpm_timesteps // self.config.ddim_timesteps

        with torch.no_grad():
            text_outputs = self.text_encoder(
                input_ids=text_ids, attention_mask=text_attn
            )
            text_emb = text_outputs.last_hidden_state

        x_t = torch.randn_like(original, device=device)

        with torch.no_grad():
            for i, t_index in enumerate(timesteps):
                current_timestep = timesteps[i]

                if i % 1 == 0:

                    x_t_j = x_t.clone()
                    adm_grad = torch.zeros_like(x_t_j)
                    for j in range(N):

                        with torch.enable_grad():
                            x_t_j = x_t_j.requires_grad_(True)

                            noise_pred = checkpoint(
                                self.unet,
                                x_t_j,
                                current_timestep.expand(x_t_j.size(0)),
                                text_emb,
                                text_attn
                            ).sample

                            alpha_t = scheduler.alphas_cumprod[t_index]
                            sqrt_alpha = torch.sqrt(alpha_t + eps)
                            x0_hat = (x_t_j - torch.sqrt(1 - alpha_t + eps) * noise_pred) / sqrt_alpha

                            loss = torch.mean(mask * (x0_hat - original) ** 2)
                            loss.backward(retain_graph=False)
                            g_l = x_t_j.grad.clone()
                            x_t_j.grad = None

                        x_t_j = x_t_j.detach()

                        if j == 0:
                            adm_grad = g_l
                        else:

                            adm_flat = adm_grad.flatten(start_dim=1)
                            g_l_flat = g_l.flatten(start_dim=1)

                            sim = torch.cosine_similarity(adm_flat, g_l_flat, dim=1)
                            alpha_j = (sim + 1) / 2

                            adm_grad = alpha_j[:, None, None, None] * beta * adm_grad + \
                                       (1 - alpha_j[:, None, None, None] * beta) * g_l

                        x_t_j = x_t_j - (zeta / N) * adm_grad

                        x_t = x_t_j

                noise_pred = self.unet(
                    x_t,
                    timestep=current_timestep.expand(x_t.size(0)),
                    encoder_hidden_states=text_emb,
                    encoder_attention_mask=text_attn
                ).sample
                prev_t = max((current_timestep.item() - jump_length), 0)

                output = scheduler.step(
                    model_output=noise_pred,
                    timestep=current_timestep,
                    sample=x_t,
                    eta=0.0
                )

                x_prev = output.prev_sample

                noisy_original_prev = self._get_noisy_image(original, prev_t)
                x_prev = mask * noisy_original_prev + (1 - mask) * x_prev

                x_t = x_prev

        return x_t


    def repaint_ddim_inference(self, fabric, original, mask, text_ids, text_attn, resample_steps=None):
        

        device = fabric.device

        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        text_ids = fabric.to_device(text_ids)
        text_attn = fabric.to_device(text_attn)

        self.eval()

        scheduler = self.ddim_scheduler
        scheduler.set_timesteps(self.config.ddim_timesteps)
        timesteps = scheduler.timesteps.to(device)
        jump_length = self.config.ddpm_timesteps // self.config.ddim_timesteps  # 计算跳步长度

        with torch.no_grad():
            text_outputs = self.text_encoder(
                input_ids=text_ids,
                attention_mask=text_attn
            )
            text_emb = text_outputs.last_hidden_state

        batch_size = original.size(0)
        x_t = torch.randn_like(original, device=device)

        if resample_steps is None:
            resample_steps = scheduler.timesteps[::4].tolist()
        resample_steps = set(resample_steps)

        with torch.inference_mode():
            for i, t in enumerate(timesteps):

                with torch.no_grad():

                    noise_pred = self.unet(
                        x_t,
                        t.expand(x_t.size(0)),
                        encoder_hidden_states=text_emb,
                        encoder_attention_mask=text_attn
                    ).sample

                prev_t = max((t.item() - jump_length), 0)

                output = scheduler.step(
                    noise_pred,
                    t,
                    x_t,
                    eta=0.0
                )
                x_prev = output.prev_sample


                noisy_original_prev = self._get_noisy_image(original, prev_t)
                x_prev = mask * noisy_original_prev + (1 - mask) * x_prev

                if prev_t in resample_steps and prev_t > 0:
                    x_prev = self.resample(original, mask, x_prev, prev_t, text_emb, text_attn, device)

                x_t = x_prev

        return x_t

    def resample(self, original, mask, x_prev, prev_t, text_emb, text_attn, device):
        x_prev_denoised = x_prev
        for _ in range(self.config.resample_times):

            x_next = self._ddpm_add_noise(x_prev, prev_t, prev_t + 1)

            with torch.no_grad():
                noise_pred_next = self.unet(
                    x_next,
                    torch.tensor([prev_t + 1], device=device),
                    encoder_hidden_states=text_emb,
                    encoder_attention_mask=text_attn.to(device)
                ).sample

            x_prev_denoised = self.ddpm_scheduler.step(
                noise_pred_next,
                prev_t + 1,
                x_next
            ).prev_sample


            noisy_original_prev = self._get_noisy_image(original, prev_t)
            x_prev_denoised = mask * noisy_original_prev + (1 - mask) * x_prev_denoised

        return x_prev_denoised

    def inpaint_ddim_inference(self, fabric, original, mask, text_ids, text_attn):
        

        device = fabric.device

        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        text_ids = fabric.to_device(text_ids)
        text_attn = fabric.to_device(text_attn)

        self.eval()

        scheduler = self.ddim_scheduler
        scheduler.set_timesteps(self.config.ddim_timesteps)
        timesteps = scheduler.timesteps.to(device)
        jump_length = self.config.ddpm_timesteps // self.config.ddim_timesteps

        with torch.no_grad():
            text_outputs = self.text_encoder(
                input_ids=text_ids,
                attention_mask=text_attn
            )
            text_emb = text_outputs.last_hidden_state

        x_t = torch.randn_like(original, device=device)

        with torch.inference_mode():
            for i, t in enumerate(timesteps):

                with torch.no_grad():

                    noise_pred = self.unet(
                        x_t,
                        t.expand(x_t.size(0)),
                        encoder_hidden_states=text_emb,
                        encoder_attention_mask=text_attn
                    ).sample

                prev_t = max((t.item() - jump_length), 0)

                output = scheduler.step(
                    noise_pred,
                    t,
                    x_t,
                    eta=0.0
                )
                x_prev = output.prev_sample

                noisy_original_prev = self._get_noisy_image(original, prev_t)
                x_prev = mask * noisy_original_prev + (1 - mask) * x_prev

                x_t = x_prev

        return x_t

    def _get_noisy_image(self, original, t):
        
        noise = torch.randn_like(original, device=original.device)
        alpha_prod_t = self.ddpm_scheduler.alphas_cumprod[t]
        sqrt_alpha_prod = torch.sqrt(alpha_prod_t)
        sqrt_one_minus_alpha_prod = torch.sqrt(1 - alpha_prod_t)

        return sqrt_alpha_prod * original + sqrt_one_minus_alpha_prod * noise

    def _ddpm_add_noise(self, x_prev, t_current, t_next):
        

        noise = torch.randn_like(x_prev, device=x_prev.device)
        alpha_prod_t = self.ddpm_scheduler.alphas_cumprod[t_current]
        alpha_prod_t_next = self.ddpm_scheduler.alphas_cumprod[t_next]

        coef1 = torch.sqrt(alpha_prod_t_next / alpha_prod_t)
        coef2 = torch.sqrt(1 - alpha_prod_t_next / alpha_prod_t)

        return coef1 * x_prev + coef2 * noise
