import hydra
import torch
from omegaconf import DictConfig
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import joblib
from collections import defaultdict

from src.data.manifold_dataset import ManifoldDataset


@hydra.main(version_base=None, config_path="configs", config_name="compute_and_save_manifold.yaml")
def main(cfg: DictConfig):
    lightweight_dataset = ManifoldDataset(
        h5ad_path=cfg.h5ad_path,
        mode="lightweight",
        device=cfg.device
    )
    all_cell_types = lightweight_dataset.get_all_cell_types()
    cell_type_counts = defaultdict(int)
    for ct in tqdm(all_cell_types, desc="cell_type"):
        cell_type_counts[ct] += 1
    full_dataset = ManifoldDataset(
        h5ad_path=cfg.h5ad_path,
        map_path=cfg.map_path,
        data_min=cfg.data_min,
        data_max=cfg.data_max,
        device=cfg.device,
        mode="full"
    )
    os.makedirs(cfg.output_path, exist_ok=True)
    def dynamic_k(n_samples):
        if n_samples <= 100:
            return n_samples
        return max(100, min(500, int(n_samples * 0.05)))
    dict_file = os.path.join(cfg.output_path, "manifold_centers_dict.joblib")
    if os.path.exists(dict_file):
        print(f"find: {dict_file}")
        centers_dict = joblib.load(dict_file)
    else:
        centers_dict = {}
    existing_keys = set(centers_dict.keys())
    missing_cell_types = [
        ct for ct in cell_type_counts.keys()
        if ct not in existing_keys or cfg.force_recompute
    ]
    if not missing_cell_types:
        return
    for ct in missing_cell_types:
        count = cell_type_counts[ct]
        print(f"- {ct} (num: {count})")
    for idx, cell_type in enumerate(tqdm(missing_cell_types, desc="cell_type", total=len(missing_cell_types))):
        count = cell_type_counts[cell_type]
        indices = [i for i, ct in enumerate(all_cell_types) if ct == cell_type]
        subset = torch.utils.data.Subset(full_dataset, indices)
        dataloader = DataLoader(
            dataset=subset,
            batch_size=1024,
            num_workers=0,
            pin_memory=True,
            shuffle=False,
            drop_last=False
        )
        k = dynamic_k(count)
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=min(4096, count),
            compute_labels=False,
            random_state=42
        )
        for batch in tqdm(dataloader, desc=f"{cell_type}", leave=False):
            sparse_codes = batch["sparse_code"].squeeze(1).numpy()
            kmeans.partial_fit(sparse_codes)
        centers = kmeans.cluster_centers_
        centers_dict[cell_type] = centers
        if cfg.checkpoint_interval > 0 and (idx + 1) % cfg.checkpoint_interval == 0:
            joblib.dump(centers_dict, dict_file)
    joblib.dump(centers_dict, dict_file)



if __name__ == "__main__":
    main()