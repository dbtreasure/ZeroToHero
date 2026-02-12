import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from scene1_recap import Scene1_Recap
from scene2_bengio_paper import Scene2_BengioPaper
from scene3_embeddings import Scene3_Embeddings
from scene4_architecture import Scene4_Architecture
from scene5_forward_pass import Scene5_ForwardPass
from scene6_training import Scene6_Training
from scene7_embedding_reveal import Scene7_EmbeddingReveal
from scene8_sampling import Scene8_Sampling
from scene9_big_picture import Scene9_BigPicture

# Manim discovers scenes by checking obj.__module__.startswith(module.__name__).
# Re-exported classes keep their original __module__, so we patch it here.
for _cls in [
    Scene1_Recap,
    Scene2_BengioPaper,
    Scene3_Embeddings,
    Scene4_Architecture,
    Scene5_ForwardPass,
    Scene6_Training,
    Scene7_EmbeddingReveal,
    Scene8_Sampling,
    Scene9_BigPicture,
]:
    _cls.__module__ = __name__
