import torch
from torch_geometric.loader import DataLoader

from gnns.model_selector import ModelSelector
from utils.dataset_util.dataset_loaders import DatasetLoader
from utils.predictor_metrics import regression_metrics


class GNNTrainer:
    def __init__(
        self,
        dataset_name,
        model_name,
        lr=0.001,
        epochs=3000,
        clip_max=2.0,
        batch_size=64,
        early_stopping=500,
        seed=42,
        eval_enabled=True,
    ):
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.lr = lr
        self.epochs = epochs
        self.clip_max = clip_max

        self.batch_size = batch_size

        if self.model_name == "GAT":
            self.batch_size = 1

        if model_name == "RegGCN":
            self.batch_size = 1

        self.early_stopping = early_stopping
        self.seed = seed
        self.eval_enabled = eval_enabled
        self.logging = True
        if model_name == "RegGCN":
            self.input_type = "dense"
        else:
            self.input_type = "sparse"

        if dataset_name in ["bareg1", "bareg2", "crippen", "triangles", "triangles_small"]:
            self.type = "reg"
        else:
            self.type = "cls"

        self.dataset_loader = DatasetLoader(self.dataset_name, self.input_type, self.type)
        self.dataset_loader.load_dataset()
        self.dataset_loader.create_data_list()

        self.model_manager = ModelSelector(model_name, dataset_name)
        self.model_manager.model.type = self.type
        pass

    def train_graph(self):
        return self.train()

    @staticmethod
    def evaluate(out, labels):
        return torch.nn.functional.mse_loss(out, labels.reshape_as(out)).sqrt()

    def train(self):
        model = self.model_manager.model

        train_loader = DataLoader(
            self.dataset_loader.train_data_list, batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            self.dataset_loader.val_data_list, batch_size=self.batch_size, shuffle=False
        )
        # test_loader = DataLoader(self.dataset_loader.test_data_list, batch_size=self.batch_size, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        best_val_rmse = 99999999
        best_val_mape = 99999999
        best_val_loss = 99999999
        best_epoch = -1

        for epoch in range(0, self.epochs):
            model.train()

            # Use pytorch-geometric batching method
            for data in train_loader:
                optimizer.zero_grad()
                out = model(data.x, data.edge_index, data.batch, data.edge_mask)
                loss = model.loss(out, data.y).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max)
                optimizer.step()

            model.eval()
            # Evaluate train

            if self.type == "reg":
                train_rmse, train_mape = regression_metrics(model, train_loader)
                val_rmse, val_mape = regression_metrics(model, val_loader)
                if val_mape < best_val_mape:  # New best results
                    if self.logging:
                        print("Val improved")
                        print(
                            f"Epoch: {epoch}, train_rmse: {train_rmse:.6f}, train_mape: {train_mape: .6f}, "
                            f"val_rmse: {val_rmse:.6f}, val_mape: {val_mape: .6f}"
                        )

                    best_val_rmse = val_rmse
                    best_val_mape = val_mape
                    best_epoch = epoch
                    self.model_manager.store_checkpoint(
                        self.model_name, self.dataset_name, model, train_mape, val_mape, best_epoch
                    )

                # Early stopping
                if epoch - best_epoch > self.early_stopping:
                    break
            elif self.type == "cls":
                with torch.no_grad():
                    # there are three loss: cross entropy for cls, mse and mape for reg
                    train_loss = 0
                    for data in train_loader:
                        out = model(data.x, data.edge_index, data.batch, data.edge_mask)
                        train_loss += model.loss(out, data.y).sum()
                        # assert 0

                    train_len = self.dataset_loader.train_mask
                    train_loss = float(train_loss) / int(len(train_len))

                    def do_val_alt(the_loader, the_len):
                        the_loss = 0.0
                        for data in the_loader:
                            out = model(data.x, data.edge_index, data.batch, data.edge_mask)
                            the_loss += model.loss(out, data.y).sum()
                        # print('val mape: ', val_mape, len(val_set_alt))
                        the_loss = float(the_loss) / the_len
                        return the_loss

                    val_loss = do_val_alt(val_loader, int(len(self.dataset_loader.val_mask)))

                if val_loss < best_val_loss:  # New best results
                    if self.logging:
                        print("Val improved")
                        print(
                            f"Epoch: {epoch}, train_rmse: {train_loss:.6f}, "
                            f"val_loss: {val_loss:.6f}"
                        )

                    best_val_loss = val_loss
                    best_epoch = epoch
                    self.model_manager.store_checkpoint(
                        self.model_name, self.dataset_name, model, train_loss, val_loss, best_epoch
                    )

                # Early stopping
                if epoch - best_epoch > self.early_stopping:
                    break
                pass
            else:
                assert 0

        if model.type == "reg":
            self.model_manager.store_best_checkpoint(
                self.model_name, self.dataset_name, model, train_mape, val_mape, best_epoch
            )
        elif model.type == "cls":
            self.model_manager.store_best_checkpoint(
                self.model_name, self.dataset_name, model, train_loss, val_loss, best_epoch
            )

        pass
