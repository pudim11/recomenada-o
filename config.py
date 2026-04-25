import yaml
from dataclasses import dataclass


@dataclass
class Config:
    # model
    embedding_dim: int
    num_heads: int
    dropout: float
    user_id_dim: int
    max_title_len: int
    max_history: int
    # training
    batch_size: int
    epochs: int
    learning_rate: float
    neg_samples: int
    warmup_steps: int
    # bert
    bert_model_name: str
    bert_output_dim: int
    cache_path: str
    # paths
    train_dir: str
    dev_dir: str

    def __post_init__(self):
        """
        Validação automática logo após a criação do objeto.
        Falha cedo com mensagem clara em vez de quebrar no meio do treino.
        """
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) precisa ser divisível por "
                f"num_heads ({self.num_heads}). "
                f"Sugestão: use num_heads={self.embedding_dim // (self.embedding_dim // self.num_heads)}."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"dropout deve estar em [0, 1). Recebido: {self.dropout}"
            )
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate deve ser positivo. Recebido: {self.learning_rate}"
            )
        if self.neg_samples < 1:
            raise ValueError(
                f"neg_samples deve ser >= 1. Recebido: {self.neg_samples}"
            )


def load_config(path="config.yaml") -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)

    raw["training"]["learning_rate"] = float(raw["training"]["learning_rate"])
    return Config(
        **raw["model"],
        **raw["training"],
        bert_model_name=raw["bert"]["model_name"],
        bert_output_dim=raw["bert"]["output_dim"],
        cache_path=raw["bert"]["cache_path"],
        train_dir=raw["paths"]["train_dir"],
        dev_dir=raw["paths"]["dev_dir"],
    )