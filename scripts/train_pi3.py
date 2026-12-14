import sys
sys.path.insert(0, '.')

import hydra
from hydra.utils import get_class

@hydra.main(version_base="1.2", config_path="../configs", config_name="default")
def main(hydra_cfg):
    trainer = get_class(hydra_cfg.trainer)(hydra_cfg)
    trainer.train()

if __name__ == '__main__':
    main()
