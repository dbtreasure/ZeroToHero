import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from scene1_the_problem import Scene1_TheProblem
from scene2_chars_to_numbers import Scene2_CharsToNumbers
from scene3_concatenating import Scene3_ConcatenatingInputs
from scene4_network import Scene4_Network
from scene5_forward_flow import Scene5_ForwardFlow
from scene6_loss import Scene6_Loss
from scene7_loss_landscape import Scene7_LossLandscape
from scene8_weights_evolve import Scene8_WeightsEvolve
from scene9_sampling import Scene9_Sampling
from scene10_big_picture import Scene10_BigPicture

# Manim discovers scenes by checking obj.__module__.startswith(module.__name__).
# Re-exported classes keep their original __module__, so we patch it here.
for _cls in [
    Scene1_TheProblem,
    Scene2_CharsToNumbers,
    Scene3_ConcatenatingInputs,
    Scene4_Network,
    Scene5_ForwardFlow,
    Scene6_Loss,
    Scene7_LossLandscape,
    Scene8_WeightsEvolve,
    Scene9_Sampling,
    Scene10_BigPicture,
]:
    _cls.__module__ = __name__
