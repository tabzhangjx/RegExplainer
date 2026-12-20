"""Read and write the original checkpoint format without purging previous runs."""

import shutil

import torch

from utils.paths import checkpoint_dir


class Checkpoints:
    def store_checkpoint(self, model_name, dataset, model, train_acc, val_acc, epoch=-1):
        folder = checkpoint_dir(model_name, dataset)
        folder.mkdir(exist_ok=True, parents=True)
        filename = "best_model" if epoch == -1 else f"model_{epoch}"
        torch.save(
            {"model_state_dict": model.state_dict(), "train_acc": train_acc, "val_acc": val_acc},
            folder / filename,
        )

    def store_best_checkpoint(self, model_name, dataset, model, train_acc, val_acc, epoch=-1):
        if epoch == -1:
            return self.store_checkpoint(model_name, dataset, model, train_acc, val_acc)
        folder = checkpoint_dir(model_name, dataset)
        shutil.copyfile(folder / f"model_{epoch}", folder / "best_model")

    def load_best_model(self, best_epoch, eval_enabled):
        folder = checkpoint_dir(self.model_name, self.dataset_name)
        path = folder / ("best_model" if best_epoch == -1 else f"model_{best_epoch}")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint {path}. Train the predictor or restore a trusted checkpoint."
            )
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if eval_enabled:
            self.model.eval()
        return checkpoint
