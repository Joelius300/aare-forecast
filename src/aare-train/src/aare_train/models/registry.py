from aare_train.models import BaseTrainer, Chronos2Trainer, GRUTrainer, LRTrainer, TSMixerTrainer

MODEL_TRAINERS: dict[str, type[BaseTrainer]] = {
    "CHRONOS2": Chronos2Trainer,
    "GRU": GRUTrainer,
    "LR": LRTrainer,
    "TSMIXER": TSMixerTrainer,
}
MODEL_TYPES = tuple(k.lower() for k in MODEL_TRAINERS)
