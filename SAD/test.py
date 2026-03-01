import datetime
import os
import hydra
from omegaconf import DictConfig
from pytorch_lightning import seed_everything
from tqdm import tqdm
from hydra.utils import instantiate
import torch


class LogFileHandler:
    def __init__(self, file_path):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

    def log(self, metrics):
        try:
            with open(self.file_path, "a") as f:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_line = f"{timestamp} - " + ", ".join([f"{k}: {v}" for k, v in metrics.items()])
                f.write(log_line + "\n")
        except Exception as e:
            print(f"Error writing to log file: {e}")


@hydra.main(version_base=None, config_path="configs", config_name="gene_expansion_test_m")
def main(cfg: DictConfig):
    fabric = instantiate(cfg.machine.fabric)
    fabric.launch()
    seed_everything(cfg.test.seed)
    log_file = os.path.join("test", cfg.test.data_name, datetime.datetime.now().strftime("%m-%d-%H-%M-%S") + ".log")
    file_logger = None
    if fabric.is_global_zero:
        file_logger = LogFileHandler(log_file)
    dataset = instantiate(cfg.test, _recursive_=False)
    test_loader = fabric.setup_dataloaders(dataset.test_dataloader())
    model = instantiate(cfg.model)
    model = fabric.setup(model)
    model.scheduler = cfg.test.solver
    print(f"sample: {model.scheduler}")
    target_epoch = cfg.test.epoch
    ckpt_path = f"epoch_{target_epoch}.ckpt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"error: {ckpt_path}")
    fabric.load(ckpt_path, {"model": model})
    results = test(model, test_loader, fabric, cfg, file_logger)
    fabric.print("\n" + "=" * 50)
    for metric, value in results.items():
        fabric.print(f"{metric.upper()}: {value:.6f}")
        if file_logger is not None:
            file_logger.log({f"Final_{metric}": value})

def test(model, test_loader, fabric, cfg, file_logger=None):
    model.eval()
    total_metrics = {}
    count = 0
    if fabric.is_global_zero:
        pbar = tqdm(total=len(test_loader), desc="Test: ", dynamic_ncols=True)
    else:
        pbar = None
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            metrics = model.validation_step(batch, batch_idx, fabric, stage="test", solver=cfg.test.solver)
            for k, v in metrics.items():
                if k not in total_metrics:
                    total_metrics[k] = 0.0
                total_metrics[k] += v
            count += 1
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix({k: f"{v:.4f}" for k, v in metrics.items()})
            if file_logger is not None and fabric.is_global_zero:
                log_data = {f"Test_{k}": v for k, v in metrics.items()}
                log_data["Batch"] = batch_idx
                file_logger.log(log_data)
    avg_metrics = {k: v / count for k, v in total_metrics.items()}
    if pbar is not None:
        pbar.close()
    return avg_metrics


if __name__ == "__main__":
    main()