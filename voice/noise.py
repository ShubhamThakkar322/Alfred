import noisereduce as nr
import numpy as np

def reduce_noise(audio: np.ndarray, rate: int):
    return nr.reduce_noise(y=audio, sr=rate)
