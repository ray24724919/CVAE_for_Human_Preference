"""
This version is replaced by cvae_for_LM_v9_tsne.py with DOUBLE_DATA = False.
To reproduce the original notcopy behavior, run:

    DOUBLE_DATA = False
    EPOCHS = 24
    LATENT_DIM = 8
    TEST_SPLIT = 0.1

in cvae_for_LM_v9_tsne.py and run it.
"""
import warnings
warnings.warn("Use cvae_for_LM_v9_tsne.py with DOUBLE_DATA = False instead", DeprecationWarning, stacklevel=2)

from cvae_for_LM_v9_tsne import *
