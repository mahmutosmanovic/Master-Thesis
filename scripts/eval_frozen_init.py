from . import eval_models
from .frozen_init import FrozenInitAgent


if __name__ == "__main__":

    eval_models.MAPPOAgent = FrozenInitAgent
    eval_models.main()
