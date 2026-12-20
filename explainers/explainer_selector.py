"""Resolve only the explainer requested by the experiment."""

from importlib import import_module

EXPLAINERS = {
    "GNNE": ("GNNExplainer", "GNNExplainer"),
    "PGE": ("PGExplainer", "PGExplainer"),
    "CTLPGE": ("CTLPGExplainer", "CTLPGExplainer"),
    "CTLMIXSFTPGE": ("CTLMIXSFTPGExplainer", "CTLMixUpSFTPGExplainer"),
}


class ExplainerSelector:
    def __init__(
        self,
        explainer_name,
        model_name,
        dataset_name,
        model_to_explain,
        loss_type,
        graphs,
        features,
    ):
        self.explainer_name = explainer_name

        self.model_name = model_name
        if model_name in ["GraphGCN", "GAT"]:
            self.task = "graph"
        else:
            self.task = "node"

        self.dataset_name = dataset_name
        if dataset_name in [
            "bareg1",
            "bareg2",
            "bareg3",
            "crippen",
            "triangles",
            "triangles_small",
        ]:
            self.model_type = "reg"
        else:
            self.model_type = "cls"

        self.model_to_explain = model_to_explain
        self.graphs = graphs
        self.features = features

        self.loss_type = loss_type
        self.explainer = self.select_explainer_model()

    def select_explainer_model(self):
        try:
            module, symbol = EXPLAINERS[self.explainer_name]
        except KeyError:
            raise ValueError(
                f"Unknown explainer {self.explainer_name!r}. Available: {', '.join(EXPLAINERS)}"
            ) from None
        factory = getattr(import_module(f"explainers.{module}"), symbol)
        return factory(
            self.model_to_explain,
            self.graphs,
            self.features,
            self.task,
            self.model_type,
            self.loss_type,
        )
