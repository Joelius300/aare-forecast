from aare_train.models import BaseTrainer, GRUTrainer, LRTrainer, TSMixerTrainer

MODEL_TRAINERS: dict[str, type[BaseTrainer]] = {
    "GRU": GRUTrainer,
    "LR": LRTrainer,
    "TSMIXER": TSMixerTrainer,
}
MODEL_TYPES = tuple(k.lower() for k in MODEL_TRAINERS)
