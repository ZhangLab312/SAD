
import os
from typing import Tuple

import joblib
import numpy as np
import torch
import torchvision
from omegaconf import DictConfig
import torch.nn.functional as F
from scipy.optimize import linprog
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from src.model.diffusion_model import DiffusionModel


from typing import Tuple
import warnings


warnings.filterwarnings("ignore", category=DeprecationWarning)


def constrained_mean(delta, low_bounds, up_bounds, metric):

    if len(low_bounds) == 0:
        return np.array([])

    if metric == 'l2':

        lo = np.min(low_bounds) - 1
        hi = np.max(up_bounds) + 1

        for _ in range(50):
            lam = (lo + hi) / 2
            d_i = np.clip(lam, low_bounds, up_bounds)
            total = np.sum(d_i)

            if total < delta:
                lo = lam
            elif total > delta:
                hi = lam
            else:
                break

            if hi - lo < 1e-6:
                break

        d_i = np.clip((lo + hi) / 2, low_bounds, up_bounds)
        return d_i.astype(np.float32)

    else:
        raise ValueError(f": {metric}")


def fast_batch_modify_sequence(
        X: torch.Tensor,
        Y: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        metric: str = 'l1',
        fabric=None
) -> torch.Tensor:
    
    assert X.shape == Y.shape, "X and Y must have the same shape"
    assert A.shape == B.shape and A.dim() == 2 and A.shape[1] == 1, "A and B must be (M, 1) tensors"

    if fabric is not None:
        fabric.barrier()
        device = fabric.device
        X, Y, A, B = X.to(device), Y.to(device), A.to(device), B.to(device)

    if torch.all(Y == 1):
        return X

    device = X.device
    dtype = X.dtype
    M, N = X.shape

    if metric == 'l1':
        delta = (B - A) * N
        modifiable_mask = (Y == 0)

        low_bounds = torch.empty_like(X)
        up_bounds = torch.empty_like(X)
        torch.clamp(-1 - X, min=-2, max=0, out=low_bounds)
        torch.clamp(1 - X, min=0, max=2, out=up_bounds)
        low_bounds.masked_fill_(~modifiable_mask, 0)
        up_bounds.masked_fill_(~modifiable_mask, 0)

        sort_metric = low_bounds + up_bounds
        sort_metric = sort_metric.masked_fill(
            ~modifiable_mask, torch.finfo(dtype).max
        )

        sorted_indices = torch.argsort(sort_metric.to(torch.float32), dim=1)

        low_vec = torch.gather(low_bounds, 1, sorted_indices).cumsum(1, dtype=torch.float32)
        up_vec = torch.gather(up_bounds, 1, sorted_indices).cumsum(1, dtype=torch.float32)

        target_vec = (low_vec + up_vec) / 2.0
        delta_float = delta.to(torch.float32)
        k_index = torch.searchsorted(target_vec, delta_float, right=False).clamp(0, N - 1)

        low_vals = torch.gather(low_vec, 1, k_index)
        up_vals = torch.gather(up_vec, 1, k_index)

        N_minus_k = (N - k_index).clamp_min(1).to(torch.float32)
        lambda_opt = (delta_float - (low_vals + up_vals) / 2) / N_minus_k

        lambda_opt = lambda_opt.to(dtype).expand_as(X)
        d = torch.clamp(lambda_opt, min=low_bounds, max=up_bounds)
        return torch.where(modifiable_mask, X + d, X).to(dtype)

    elif metric == 'l1_old':

        delta = (B - A) * N  # (M,1)

        modifiable_mask = (Y == 0)

        low_bounds = torch.clamp(-1 - X, min=-2, max=0).masked_fill(~modifiable_mask, 0)
        up_bounds = torch.clamp(1 - X, min=0, max=2).masked_fill(~modifiable_mask, 0)

        sort_metric = low_bounds + up_bounds
        sort_metric = sort_metric.masked_fill(~modifiable_mask, float('inf'))

        sorted_indices = torch.argsort(sort_metric, dim=1)  # (M, N)

        low_vec = torch.gather(low_bounds, 1, sorted_indices).cumsum(1, dtype=dtype)  # (M, N)
        up_vec = torch.gather(up_bounds, 1, sorted_indices).cumsum(1, dtype=dtype)  # (M, N)

        k_index = torch.searchsorted(
            (low_vec + up_vec) / 2.0,
            delta,  # 直接使用(M,1)!
            right=False
        ).clamp(0, N - 1)  # (M,1)

        low_vals = torch.gather(low_vec, 1, k_index)  # (M,1)
        up_vals = torch.gather(up_vec, 1, k_index)  # (M,1)

        N_minus_k = (N - k_index).to(dtype)  # (M,1)

        lambda_opt = (delta - (low_vals + up_vals) / 2) / N_minus_k  # (M,1)

        d = torch.clamp(
            lambda_opt.expand_as(X),
            min=low_bounds,
            max=up_bounds
        ).to(dtype)
        return torch.where(modifiable_mask, X + d, X).to(dtype)

    elif metric == "l2":

        delta = (B - A) * N  # (M,1)

        modifiable_mask = (Y == 0)

        low_bounds = torch.clamp(-1 - X, min=-2, max=0).masked_fill(~modifiable_mask, 0)
        up_bounds = torch.clamp(1 - X, min=0, max=2).masked_fill(~modifiable_mask, 0)

        sort_metric = low_bounds + up_bounds
        sort_metric = sort_metric.masked_fill(~modifiable_mask, float('inf'))

        sum_low = torch.where(modifiable_mask, low_bounds, 0).sum(dim=1, keepdim=True)
        sum_high = torch.where(modifiable_mask, up_bounds, 0).sum(dim=1, keepdim=True)
        delta_clamped = torch.clamp(delta, min=sum_low, max=sum_high)

        lamb_low = torch.full((M, 1), -3.0, device=device, dtype=dtype)
        lamb_high = torch.full((M, 1), 3.0, device=device, dtype=dtype)
        diff_threshold = 1e-6

        for _ in range(20):
            with torch.no_grad():
                lamb_mid = (lamb_low + lamb_high) / 2

                d_temp = torch.maximum(low_bounds, torch.minimum(up_bounds, lamb_mid))
                sum_d = torch.where(modifiable_mask, d_temp, 0).sum(dim=1, keepdim=True)

                update_mask = sum_d < delta_clamped
                lamb_low = torch.where(update_mask, lamb_mid, lamb_low)
                lamb_high = torch.where(~update_mask, lamb_mid, lamb_high)

                if torch.all((lamb_high - lamb_low) < diff_threshold):
                    break

        lamb_final = (lamb_low + lamb_high) / 2
        d_final = torch.maximum(low_bounds, torch.minimum(up_bounds, lamb_final))

        return torch.where(modifiable_mask, X + d_final, X)


def batch_modify_sequence(
        X: torch.Tensor,
        Y: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        metric: str = 'l2'
) -> torch.Tensor:
    
    assert X.shape == Y.shape, "X and Y must have the same shape"
    assert A.shape == B.shape and A.dim() == 2 and A.shape[1] == 1, "A and B must be (M, 1) tensors"

    M, N = X.shape
    device = X.device
    dtype = X.dtype
    X_new = X.clone()
    dist_values = torch.zeros(M, device=device, dtype=dtype)

    delta = (B - A) * N

    if torch.all(Y == 1):
        return X, torch.zeros(M, device=device, dtype=dtype)

    modifiable_mask = (Y == 0)  # (M, N)
    low_bounds = torch.clamp(-1 - X, min=-2, max=0)
    up_bounds = torch.clamp(1 - X, min=0, max=2)

    if metric == 'l1':


        sorted_indices = torch.argsort(low_bounds + up_bounds, dim=1)  # (M, N)

        low_vec = torch.gather(low_bounds, 1, sorted_indices).cumsum(1)
        up_vec = torch.gather(up_bounds, 1, sorted_indices).cumsum(1)

        k_index = torch.searchsorted(
            (low_vec + up_vec) / 2.0,
            delta.expand(-1, N),
            right=False
        ).clamp(0, N - 1)

        idx_exp = k_index.unsqueeze(1).expand(-1, N)
        low_vals = torch.gather(low_vec, 1, idx_exp[:, :1])
        up_vals = torch.gather(up_vec, 1, idx_exp[:, :1])
        lambda_opt = (delta - (low_vals + up_vals) / 2) / (N - k_index)

        d = torch.clamp(
            lambda_opt.expand_as(X),
            min=low_bounds,
            max=up_bounds
        )

        X_new = torch.where(modifiable_mask, X + d, X)

    elif metric == 'l1_old':

        for i in range(M):
            if not modifiable_mask[i].any():
                continue

            mod_idx = torch.where(modifiable_mask[i])[0]
            K = len(mod_idx)
            low_i = low_bounds[i, mod_idx].cpu().numpy()
            up_i = up_bounds[i, mod_idx].cpu().numpy()
            delta_i = delta[i].item()

            c = np.zeros(2 * K)
            c[K:] = 1
            A_eq = np.zeros((1, 2 * K))
            A_eq[0, :K] = 1
            b_eq = np.array([delta_i])

            A_ub = np.zeros((4 * K, 2 * K))
            b_ub = np.zeros(4 * K)

            A_ub[:K, :K] = np.eye(K)
            A_ub[:K, K:] = -np.eye(K)

            A_ub[K:2 * K, :K] = -np.eye(K)
            A_ub[K:2 * K, K:] = -np.eye(K)

            A_ub[2 * K:3 * K, :K] = -np.eye(K)
            b_ub[2 * K:3 * K] = -low_i

            A_ub[3 * K:4 * K, :K] = np.eye(K)
            b_ub[3 * K:4 * K] = up_i

            bounds = [(None, None)] * K + [(0, None)] * K

            try:
                res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                              bounds=bounds, method='highs')
            except Exception as e:


                d_i = constrained_mean(delta_i, low_i, up_i, 'l2')
                d_i_tensor = torch.tensor(d_i, device=device, dtype=dtype)
                X_new[i, mod_idx] = X[i, mod_idx] + d_i_tensor
                dist_values[i] = np.sqrt(np.sum(np.square(d_i)))
                continue

            if res.success:
                d_i = res.x[:K]

                d_i_tensor = torch.tensor(d_i, device=device, dtype=dtype)

                X_new[i, mod_idx] = X[i, mod_idx] + d_i_tensor
                dist_values[i] = np.sum(np.abs(d_i))
            else:


                d_i = constrained_mean(delta_i, low_i, up_i, 'l2')
                d_i_tensor = torch.tensor(d_i, device=device, dtype=dtype)
                X_new[i, mod_idx] = X[i, mod_idx] + d_i_tensor
                dist_values[i] = np.sqrt(np.sum(np.square(d_i)))

    elif metric == 'l2':


        sum_low = torch.where(modifiable_mask, low_bounds, 0).sum(dim=1, keepdim=True)
        sum_high = torch.where(modifiable_mask, up_bounds, 0).sum(dim=1, keepdim=True)

        delta_clamped = torch.clamp(delta, min=sum_low, max=sum_high)

        lamb_low = torch.full((M, 1), -3.0, device=device, dtype=dtype)
        lamb_high = torch.full((M, 1), 3.0, device=device, dtype=dtype)

        for _ in range(30):
            lamb_mid = (lamb_low + lamb_high) / 2

            d_clamped = torch.clamp(
                lamb_mid.expand_as(X),
                min=low_bounds,
                max=up_bounds
            )

            sum_d = torch.where(modifiable_mask, d_clamped, 0).sum(dim=1, keepdim=True)

            mask_low = (sum_d < delta_clamped)
            lamb_low = torch.where(mask_low, lamb_mid, lamb_low)
            lamb_high = torch.where(~mask_low, lamb_mid, lamb_high)

        final_lamb = (lamb_low + lamb_high) / 2
        d_final = torch.clamp(
            final_lamb.expand_as(X),
            min=low_bounds,
            max=up_bounds
        )

        X_new = torch.where(modifiable_mask, X + d_final, X)

        d_abs = torch.where(modifiable_mask, torch.abs(d_final), 0)


    elif metric == 'minmax':


        M_low = torch.zeros(M, 1, device=device, dtype=dtype)
        abs_low = torch.abs(low_bounds)
        abs_up = torch.abs(up_bounds)
        abs_bound = torch.where(abs_low > abs_up, abs_low, abs_up)
        M_high, _ = torch.max(torch.where(modifiable_mask, abs_bound, torch.tensor(0.0, device=device, dtype=dtype)),
                              dim=1, keepdim=True)
        M_high = torch.clamp(M_high, min=1e-6)

        for _ in range(30):
            M_mid = (M_low + M_high) / 2

            low_vals = torch.maximum(low_bounds, -M_mid)
            high_vals = torch.minimum(up_bounds, M_mid)

            sum_low_val = torch.where(modifiable_mask, low_vals, 0).sum(dim=1, keepdim=True)
            sum_high_val = torch.where(modifiable_mask, high_vals, 0).sum(dim=1, keepdim=True)

            feasible = (sum_low_val <= delta) & (delta <= sum_high_val)

            M_high = torch.where(feasible, M_mid, M_high)
            M_low = torch.where(feasible, M_low, M_mid)

        low_vals_final = torch.maximum(low_bounds, -M_high)
        high_vals_final = torch.minimum(up_bounds, M_high)

        d_minmax = low_vals_final.clone()
        current_sum = torch.where(modifiable_mask, d_minmax, 0).sum(dim=1, keepdim=True)
        rem = delta - current_sum

        slack = high_vals_final - low_vals_final
        slack_sum = torch.where(modifiable_mask, slack, 0).sum(dim=1, keepdim=True)
        slack_sum = torch.clamp(slack_sum, min=1e-10)

        ratio = rem / slack_sum
        d_add = slack * ratio

        d_minmax += d_add
        X_new = torch.where(modifiable_mask, X + d_minmax, X)

        d_abs = torch.abs(d_minmax)
        dist_values, _ = torch.max(torch.where(modifiable_mask, d_abs, torch.zeros_like(d_abs)), dim=1)

    else:
        raise ValueError(f": {metric}. ")

    return X_new


class ManifoldDiffusionModel(DiffusionModel):
    def __init__(self, model_config: DictConfig, **kwargs):
        super().__init__(model_config)
        self.correction_steps = {

            480: list(range(78, 90)),
            380: list(range(56, 78)),
            280: list(range(34, 56)),
            180: list(range(12, 34)),
            80: list(range(0, 12))
        }
        self.correction_steps = {

            480: list(range(0, 12)),
            380: list(range(12, 34)),
            280: list(range(34, 56)),
            180: list(range(56, 78)),
            80: list(range(78, 90))
        }
        self.correction_steps = {

            480: list(range(78, 90)),
            380: list(range(56, 90)),
            280: list(range(34, 90)),
            180: list(range(12, 90)),
            80: list(range(0, 90))
        }
        self.correction_steps = {

            480: list(range(0, 90)),
            380: list(range(0, 78)),
            280: list(range(0, 56)),
            180: list(range(0, 34)),
            80: list(range(0, 12))
        }
        print("correction step: ", self.correction_steps)
        self.manifold_dictionary = joblib.load(self.config.manifold_path)

    def fast_projection(self, X, Y, T, max_iters=50, device='cuda'):

        X = X.clone().detach().to(device).float().requires_grad_(True)
        if not isinstance(Y, torch.Tensor):
            Y = torch.tensor(Y, dtype=torch.float32, device=device)
        else:
            Y = Y.to(device).float()
        T = T.clone().detach().to(device).float()

        with torch.no_grad():
            mean = Y.mean(dim=0, keepdim=True)
            cov = torch.cov(Y.T)
            reg = 1e-6 * torch.eye(cov.size(0), device=device)
            cov_inv = torch.linalg.pinv(cov + reg)

        delta = torch.zeros_like(X, requires_grad=True, device=device)
        optimizer = torch.optim.LBFGS([delta], lr=0.2, max_iter=4, history_size=5, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad()

            X_hat = X + delta

            diff = X_hat - mean
            mal_dist = torch.sum(diff * (diff @ cov_inv))

            rand_idx = torch.randperm(Y.size(0))[:20]
            nn_dist = torch.cdist(X_hat, Y[rand_idx]).min()

            loss = mal_dist + 0.2 * nn_dist

            loss.backward()
            return loss

        for _ in range(max(max_iters // 4, 1)):
            optimizer.step(closure)

            with torch.no_grad():
                T = torch.abs(T)
                delta.data = torch.clamp(delta.data, -T, T)

        return (X + delta).detach()

    def correction(self, original, x0_pred, mask, scheduler, t, cell_type, text_emb, text_attn, modify_layer, fabric,
                   device):

        x0_pred_cor = original * mask + x0_pred * (1 - mask)
        X_batch = self.get_sparse_code(x0_pred_cor)
        T_batch = self.get_sparse_code((1 - mask))

        X_hat_batch = torch.zeros_like(X_batch)

        for b in range(x0_pred.shape[0]):
            X = X_batch[b].unsqueeze(0)
            if cell_type[b] in self.manifold_dictionary:
                Y = self.manifold_dictionary[cell_type[b]]
            else:
                print("[Warning] cell type not found in manifold dictionary]")
                Y = self.manifold_dictionary["Mast Cell"]
            if not isinstance(Y, torch.Tensor):
                Y = torch.tensor(Y, device=device, dtype=torch.float32)
            else:
                Y = Y.to(device)
            T = T_batch[b]
            T = torch.abs(T)

            X_hat_batch[b] = self.fast_projection(X, Y, T, max_iters=30, device=device)

        for layer in modify_layer:
            X = self.extract_layer_i(x0_pred_cor, layer)
            Y = self.extract_layer_i(mask, layer)

            A = X.mean(dim=1, keepdim=True)
            B = X_hat_batch[:, layer].unsqueeze(1)

            Y_new = fast_batch_modify_sequence(X, Y, A, B, "l1_old")

            x0_pred_cor = self.restore_layer_i(x0_pred_cor, Y_new, layer)

        x0_pred_cor = x0_pred_cor.unsqueeze(1)

        x_t = self._get_noisy_image(x0_pred_cor * (1 - mask) + original * mask, t)


        with torch.no_grad():

            noise_pred = self.unet(
                x_t,
                t.expand(x_t.size(0)),
                encoder_hidden_states=text_emb,
                encoder_attention_mask=text_attn
            ).sample

            if self.scheduler == "manifold_ddim":
                x_prev = scheduler.step(
                    noise_pred,
                    t,
                    x_t,
                    eta=0.0
                ).prev_sample

            else:
                x_prev = scheduler.step(
                    noise_pred,
                    t,
                    x_t,

                ).prev_sample

        return x_prev

    def get_chebyshev_coordinates(self, i: int, device=None):
        
        H, W = 180, 180
        center = (W - 1) / 2.0

        y, x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )

        dist = torch.max(torch.abs(x - center), torch.abs(y - center))

        mask = (torch.floor(dist) == i)

        positions = torch.nonzero(mask, as_tuple=True)
        return positions[0], positions[1]  # (rows, cols)

    def extract_layer_i(self, X: torch.Tensor, i: int) -> torch.Tensor:
        
        if X.dim() == 4:

            X = X.squeeze(1)
        assert len(X.shape) == 3, "[B, H, W]"

        B = X.shape[0]
        device = X.device

        rows, cols = self.get_chebyshev_coordinates(i, device=device)
        num_pixels = rows.shape[0]

        batch_indices = torch.arange(B, device=device).view(B, 1).expand(-1, num_pixels).flatten()
        row_indices = rows.view(1, -1).expand(B, -1).flatten()
        col_indices = cols.view(1, -1).expand(B, -1).flatten()

        values = X[batch_indices, row_indices, col_indices]

        return values.view(B, num_pixels)

    def restore_layer_i(self, X: torch.Tensor, Y: torch.Tensor, i: int) -> torch.Tensor:
        
        if X.dim() == 4:

            X = X.squeeze(1)
        assert len(X.shape) == 3, "[B, H, W]"
        B, H, W = X.shape
        device = X.device

        rows, cols = self.get_chebyshev_coordinates(i, device=device)
        num_pixels = rows.shape[0]

        assert Y.shape == (B, num_pixels), f"{[B, num_pixels]}，{Y.shape}"

        batch_indices = torch.arange(B, device=device).view(B, 1).expand(-1, num_pixels).flatten()
        row_indices = rows.view(1, -1).expand(B, -1).flatten()
        col_indices = cols.view(1, -1).expand(B, -1).flatten()

        restored = X.clone()

        restored[batch_indices, row_indices, col_indices] = Y.flatten()


        return restored

    def get_sparse_code(self, gene_matrix):
        if gene_matrix.dim() == 4:

            gene_matrix = gene_matrix.squeeze(1)
        B, H, W = gene_matrix.shape
        device = gene_matrix.device
        assert H == 180 and W == 180, "180x180"

        center = (W - 1) / 2.0

        y, x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )
        chebyshev_dist = torch.max(torch.abs(x - center), torch.abs(y - center))

        flat_dist = chebyshev_dist.view(-1).long()  # [32400]
        flat_genes = gene_matrix.view(B, -1)  # [B, 32400]

        dtype = gene_matrix.dtype

        layer_sums = torch.zeros(B, 90, device=device, dtype=dtype)
        layer_counts = torch.zeros(B, 90, device=device, dtype=dtype)

        layer_sums.scatter_add_(
            1,
            flat_dist.unsqueeze(0).expand(B, -1),
            flat_genes
        )
        layer_counts.scatter_add_(
            1,
            flat_dist.unsqueeze(0).expand(B, -1),
            torch.ones_like(flat_genes)
        )

        sparse_code = torch.where(
            layer_counts > 0,
            layer_sums / layer_counts,
            torch.zeros(1, device=device)
        )

        return sparse_code

    def manifold_dpm_inference(self, fabric, original, mask, cell_type, text_ids, text_attn):

        device = fabric.device

        original = fabric.to_device(original)
        mask = fabric.to_device(mask)
        text_ids = fabric.to_device(text_ids)
        text_attn = fabric.to_device(text_attn)

        self.eval()

        scheduler = self.dpm_scheduler
        scheduler.set_timesteps(self.config.dpm_timesteps)
        timesteps = scheduler.timesteps.to(device)
        jump_length = self.config.ddpm_timesteps // self.config.dpm_timesteps

        with torch.no_grad():
            text_outputs = self.text_encoder(
                input_ids=text_ids,
                attention_mask=text_attn
            )
            text_emb = text_outputs.last_hidden_state

        x_t = torch.randn_like(original, device=device)


        for i, t in enumerate(timesteps):

            with torch.no_grad():

                noise_pred = self.unet(
                    x_t,
                    t.expand(x_t.size(0)),
                    encoder_hidden_states=text_emb,
                    encoder_attention_mask=text_attn
                ).sample

            prev_t = max((t.item() - jump_length), 0)

            x_prev = scheduler.step(
                noise_pred,
                t,
                x_t,

            ).prev_sample

            alpha_bar_t = scheduler.alphas_cumprod[t]
            x_0_pred = (x_t - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)

            noisy_original_prev = self._get_noisy_image(original, prev_t)
            x_prev = mask * noisy_original_prev + (1 - mask) * x_prev

            if prev_t in self.correction_steps and prev_t > 0:
                modify_layer = self.correction_steps[t]
                x_prev = self.correction(original, x_0_pred, mask, scheduler, t, cell_type, text_emb, text_attn,
                                         modify_layer, device)

            x_t = x_prev

        return x_t

    def manifold_ddim_inference(self, fabric, original, mask, cell_type, text_ids, text_attn):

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

        batch_size = original.size(0)
        x_t = torch.randn_like(original, device=device)


        for i, t in enumerate(timesteps):

            with torch.no_grad():

                noise_pred = self.unet(
                    x_t,
                    t.expand(x_t.size(0)),
                    encoder_hidden_states=text_emb,
                    encoder_attention_mask=text_attn
                ).sample

            prev_t = int(max((t.item() - jump_length), 0))

            x_prev = scheduler.step(
                noise_pred,
                t,
                x_t,
                eta=0.0
            ).prev_sample

            x_0_pred = scheduler.step(
                noise_pred,
                t,
                x_t,
                eta=0.0
            ).pred_original_sample

            noisy_original_prev = self._get_noisy_image(original, prev_t)
            x_prev = mask * noisy_original_prev + (1 - mask) * x_prev

            if prev_t in self.correction_steps:

                modify_layer = self.correction_steps[prev_t]
                x_prev = self.correction(original, x_0_pred, mask, scheduler, t, cell_type, text_emb, text_attn,  modify_layer, fabric, device)

            x_t = x_prev

        return x_t

    def validation_step(self, batch, batch_idx, fabric, stage="test", solver="repaint_ddim"):

        if solver == "manifold_ddim":
            filled_genes = self.manifold_ddim_inference(
                fabric,
                batch["gene_matrix"],
                batch["gene_mask"],
                batch["cell_type"],
                batch["text_input_ids"],
                batch["text_attention_mask"]
            )
        elif solver == "inpaint_repaint":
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

        self.config.solver_type = solver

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
