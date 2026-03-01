import os
from datetime import time
from typing import Tuple

import joblib
import numpy as np
import torch
import torchvision
from datasets import tqdm
from omegaconf import DictConfig
import torch.nn.functional as F
from scipy.optimize import linprog
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from src.model.diffusion_model import DiffusionModel


class A_functions:
    

    def V(self, vec):
        
        raise NotImplementedError()

    def Vt(self, vec):
        
        raise NotImplementedError()

    def U(self, vec):
        
        raise NotImplementedError()

    def Ut(self, vec):
        
        raise NotImplementedError()

    def singulars(self):
        
        raise NotImplementedError()

    def add_zeros(self, vec):
        
        raise NotImplementedError()

    def A(self, vec):
        
        temp = self.Vt(vec)
        singulars = self.singulars()
        return self.U(singulars * temp[:, :singulars.shape[0]])

    def At(self, vec):
        
        temp = self.Ut(vec)
        singulars = self.singulars()
        return self.V(self.add_zeros(singulars * temp[:, :singulars.shape[0]]))

    def A_pinv(self, vec):
        
        temp = self.Ut(vec)
        singulars = self.singulars()

        factors = 1. / singulars
        factors[singulars == 0] = 0.

        temp[:, :singulars.shape[0]] = temp[:, :singulars.shape[0]] * factors
        return self.V(self.add_zeros(temp))

    def A_pinv_eta(self, vec, eta):
        
        temp = self.Ut(vec)
        singulars = self.singulars()
        factors = singulars / (singulars * singulars + eta)

        temp[:, :singulars.shape[0]] = temp[:, :singulars.shape[0]] * factors
        return self.V(self.add_zeros(temp))

    def Lambda(self, vec, a, sigma_y, sigma_t, eta):
        raise NotImplementedError()

    def Lambda_noise(self, vec, a, sigma_y, sigma_t, eta, epsilon):
        raise NotImplementedError()

class Inpainting(A_functions):
    def __init__(self, channels, img_dim, missing_indices, device):
        self.channels = channels
        self.img_dim = img_dim
        self._singulars = torch.ones(channels * img_dim ** 2 - missing_indices.shape[0]).to(device)
        self.missing_indices = missing_indices
        self.kept_indices = torch.Tensor([i for i in range(channels * img_dim ** 2) if i not in missing_indices]).to(
            device).long()

    def V(self, vec):
        temp = vec.clone().reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        out[:, self.kept_indices] = temp[:, :self.kept_indices.shape[0]]
        out[:, self.missing_indices] = temp[:, self.kept_indices.shape[0]:]
        return out.reshape(vec.shape[0], -1, self.channels).permute(0, 2, 1).reshape(vec.shape[0], -1)

    def Vt(self, vec):
        temp = vec.clone().reshape(vec.shape[0], self.channels, -1).permute(0, 2, 1).reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        out[:, :self.kept_indices.shape[0]] = temp[:, self.kept_indices]
        out[:, self.kept_indices.shape[0]:] = temp[:, self.missing_indices]
        return out

    def U(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def Ut(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def singulars(self):
        return self._singulars

    def add_zeros(self, vec):
        temp = torch.zeros((vec.shape[0], self.channels * self.img_dim ** 2), device=vec.device)
        reshaped = vec.clone().reshape(vec.shape[0], -1)
        temp[:, :reshaped.shape[1]] = reshaped
        return temp

    def Lambda(self, vec, a, sigma_y, sigma_t, eta):

        temp = vec.clone().reshape(vec.shape[0], self.channels, -1).permute(0, 2, 1).reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        out[:, :self.kept_indices.shape[0]] = temp[:, self.kept_indices]
        out[:, self.kept_indices.shape[0]:] = temp[:, self.missing_indices]

        singulars = self._singulars
        lambda_t = torch.ones(temp.size(1), device=vec.device)
        temp_singulars = torch.zeros(temp.size(1), device=vec.device)
        temp_singulars[:singulars.size(0)] = singulars
        singulars = temp_singulars
        inverse_singulars = 1. / singulars
        inverse_singulars[singulars == 0] = 0.

        if a != 0 and sigma_y != 0:
            change_index = (sigma_t < a * sigma_y * inverse_singulars) * 1.0
            lambda_t = lambda_t * (-change_index + 1.0) + change_index * (
                    singulars * sigma_t * (1 - eta ** 2) ** 0.5 / a / sigma_y)

        lambda_t = lambda_t.reshape(1, -1)
        out = out * lambda_t

        result = torch.zeros_like(temp)
        result[:, self.kept_indices] = out[:, :self.kept_indices.shape[0]]
        result[:, self.missing_indices] = out[:, self.kept_indices.shape[0]:]
        return result.reshape(vec.shape[0], -1, self.channels).permute(0, 2, 1).reshape(vec.shape[0], -1)

    def Lambda_noise(self, vec, a, sigma_y, sigma_t, eta, epsilon):
        temp_vec = vec.clone().reshape(vec.shape[0], self.channels, -1).permute(0, 2, 1).reshape(vec.shape[0], -1)
        out_vec = torch.zeros_like(temp_vec)
        out_vec[:, :self.kept_indices.shape[0]] = temp_vec[:, self.kept_indices]
        out_vec[:, self.kept_indices.shape[0]:] = temp_vec[:, self.missing_indices]

        temp_eps = epsilon.clone().reshape(vec.shape[0], self.channels, -1).permute(0, 2, 1).reshape(vec.shape[0], -1)
        out_eps = torch.zeros_like(temp_eps)
        out_eps[:, :self.kept_indices.shape[0]] = temp_eps[:, self.kept_indices]
        out_eps[:, self.kept_indices.shape[0]:] = temp_eps[:, self.missing_indices]

        singulars = self._singulars
        d1_t = torch.ones(temp_vec.size(1), device=vec.device) * sigma_t * eta
        d2_t = torch.ones(temp_vec.size(1), device=vec.device) * sigma_t * (1 - eta ** 2) ** 0.5

        temp_singulars = torch.zeros(temp_vec.size(1), device=vec.device)
        temp_singulars[:singulars.size(0)] = singulars
        singulars = temp_singulars
        inverse_singulars = 1. / singulars
        inverse_singulars[singulars == 0] = 0.

        if a != 0 and sigma_y != 0:
            change_index = (sigma_t < a * sigma_y * inverse_singulars) * 1.0
            d1_t = d1_t * (-change_index + 1.0) + change_index * sigma_t * eta
            d2_t = d2_t * (-change_index + 1.0)

            change_index = (sigma_t > a * sigma_y * inverse_singulars) * 1.0
            d1_t = d1_t * (-change_index + 1.0) + torch.sqrt(
                change_index * (sigma_t ** 2 - a ** 2 * sigma_y ** 2 * inverse_singulars ** 2))
            d2_t = d2_t * (-change_index + 1.0)

            change_index = (singulars == 0) * 1.0
            d1_t = d1_t * (-change_index + 1.0) + change_index * sigma_t * eta
            d2_t = d2_t * (-change_index + 1.0) + change_index * sigma_t * (1 - eta ** 2) ** 0.5

        d1_t = d1_t.reshape(1, -1)
        d2_t = d2_t.reshape(1, -1)
        out_vec = out_vec * d1_t
        out_eps = out_eps * d2_t

        result_vec = torch.zeros_like(temp_vec)
        result_vec[:, self.kept_indices] = out_vec[:, :self.kept_indices.shape[0]]
        result_vec[:, self.missing_indices] = out_vec[:, self.kept_indices.shape[0]:]
        result_vec = result_vec.reshape(vec.shape[0], -1, self.channels).permute(0, 2, 1).reshape(vec.shape[0], -1)

        result_eps = torch.zeros_like(temp_eps)
        result_eps[:, self.kept_indices] = out_eps[:, :self.kept_indices.shape[0]]
        result_eps[:, self.missing_indices] = out_eps[:, self.kept_indices.shape[0]:]
        result_eps = result_eps.reshape(vec.shape[0], -1, self.channels).permute(0, 2, 1).reshape(vec.shape[0], -1)

        return result_vec + result_eps


class DeqIRDiffusionModel(DiffusionModel):
    def __init__(self, model_config: DictConfig, **kwargs):
        super().__init__(model_config)
        self.deq_timestep = 15
        self.eta = 0.15

    def compute_x_tk(self, z_s, t_index, A, x_T, abars):
        
        T = len(abars)
        k = T - t_index - 1

        I_minus_pinv = torch.eye(A.size(0)) - A.pinv()
        coeff = torch.sqrt(abars[k] / abars[0])  # √(ᾱ_k / ᾱ_T)

        term1 = coeff * (I_minus_pinv @ x_T)
        term2 = A.pinv(z_s[t_index])

        weighted_sum = 0
        for j in range(k + 1, T):
            weight = torch.sqrt(abars[k] / abars[j])
            weighted_sum += weight * (I_minus_pinv @ z_s[j])

        return term1 + term2 + weighted_sum

    def anderson_solver(self, F, x_init, y, A, max_iter=15, m=5):
        
        x = x_init.clone()
        residuals = []
        history = [x]

        for k in range(max_iter):
            x_new = F(x, y, A)
            g = x_new - x
            residuals.append(g)

            m_k = min(m, k + 1)
            if m_k == 0:
                x_next = x_new
            else:

                G = torch.stack(residuals[-m_k:], dim=0)  # [m_k, ...]

                try:

                    G_flat = G.view(m_k, -1)
                    A_mat = G_flat @ G_flat.t()
                    b = torch.ones(m_k, 1, device=G.device)
                    alpha = torch.linalg.lstsq(A_mat, b)[0]
                    alpha = alpha / alpha.sum()  # 确保Σα=1
                except:
                    alpha = torch.ones(m_k, device=G.device) / m_k

                x_next = torch.zeros_like(x_new)
                for i in range(m_k):
                    x_next += alpha[i] * F(history[-(m_k - i)], y, A)

            history.append(x_next)
            x = x_next

        return x

    def compute_x_states(self, z_s, A, x_T, alpha_bars):
        
        T = len(alpha_bars)
        I_minus_Apinv = torch.eye(A.size(0)) - A.pinv()

        new_states = []
        for k in range(T):


            coeff1 = torch.sqrt(alpha_bars[T - k - 1] / alpha_bars[T - 1])
            term1 = coeff1 * (I_minus_Apinv @ x_T)

            term2 = A.pinv(z_s[k])

            sum_term = 0
            for s in range(T - k - 1, T):
                weight = torch.sqrt(alpha_bars[T - k - 1] / alpha_bars[s])
                sum_term += weight * (I_minus_Apinv @ z_s[s])

            new_states.append(term1 + term2 + sum_term)

        return torch.stack(new_states)

    def calculate_coefficients(self, alpha_bars):
        
        T = len(alpha_bars)
        c0_list = []
        c1_list = []
        c2_list = []
        eta = self.eta

        for i in range(T):

            abar_t = alpha_bars[i]

            if i == 0:
                alpha_t = abar_t
            else:
                alpha_t = abar_t / alpha_bars[i - 1]

            sqrt_one_minus_abar = torch.sqrt(1 - abar_t)
            c0_val = sqrt_one_minus_abar * (torch.sqrt(1 - eta ** 2) - (1 - eta ** 2))
            c1_val = sqrt_one_minus_abar * eta
            c2_val = torch.sqrt(1 - eta ** 2) * sqrt_one_minus_abar

            c0_list.append(c0_val)
            c1_list.append(c1_val)
            c2_list.append(c2_val)

        return c0_list, c1_list, c2_list

    def deqir_ddim_inference(self, fabric, original, mask, text_ids, text_attn, total_steps=15, opt_steps=5, lr=0.01):

        device = fabric.device
        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        self.eval()

        with torch.no_grad():
            text_outputs = self.text_encoder(input_ids=text_ids, attention_mask=text_attn)
            text_emb = text_outputs.last_hidden_state

        A = lambda x: mask * x
        A_pinv = lambda y: y

        x_T = torch.randn_like(original, device=device)
        x_T.requires_grad_(True)

        scheduler = self.ddim_scheduler
        scheduler.set_timesteps(total_steps)
        timesteps = scheduler.timesteps.to(device)
        alpha_bars = scheduler.alphas_cumprod[timesteps]

        c0, c1, c2 = self.calculate_coefficients(alpha_bars)

        def F(x_states, y, A):

            z_s_list = []
            for i, t in enumerate(timesteps):

                noise_pred = self.unet(x_states[i], t.expand(x_states.size(1)), text_emb).sample

                z_s = c0[i] * noise_pred + c1[i] * A_pinv(y) + c2[i] * torch.randn_like(y)
                z_s_list.append(z_s)

            return self.compute_x_states(z_s_list, A, x_T, alpha_bars)

        for opt_step in range(opt_steps):
            with torch.no_grad():

                x_states = x_T.repeat(len(timesteps), 1, 1, 1)

                x_states = self.anderson_solver(
                    F, x_states, original, A, max_iter=15
                )
                x0_star = x_states[-1]

            with torch.enable_grad():

                loss = F.mse_loss(A(x0_star), original)
                loss.backward()

                with torch.no_grad():
                    x_T.data -= lr * x_T.grad.data
                    x_T.grad.zero_()

        return x0_star.detach()

    def validation_step(self, batch, batch_idx, fabric, stage="test", solver="repaint_ddim"):

        if solver == "manifold_dpm":
            filled_genes = self.manifold_dpm_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["cell_type"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "manifold_ddim":
            filled_genes = self.manifold_ddim_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["cell_type"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "deqir_ddim":
            filled_genes = self.deqir_ddim_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["cell_type"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "repaint_ddim":
            filled_genes = self.repaint_ddim_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "unmask_ddim":
            filled_genes = self.unmask_ddim_inference(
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
                data_range = 1.0  #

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

            self.save_results(sorted_genes)

        return {
            "mse": total_mse,
            "pcc": total_pcc,
            "cossim": total_cossim,
            "ssim": total_ssim,
        }