import pvporcupine
import sounddevice as sd
import numpy as np
from voice.noise import reduce_noise

class WakeWordListener:
    def __init__(self, keyword="alfred", sample_rate=16000):
        self.sample_rate = sample_rate
        self.porcupine = pvporcupine.create(
            keywords=[keyword]
        )
        self.frame_length = self.porcupine.frame_length

    def listen_for_wake_word(self, timeout_seconds=15):
        """
        Listens in chunks until wake word detected or timeout
        """
        detected = False
        audio_buffer = []

        def callback(indata, frames, time, status):
            nonlocal detected
            pcm = indata[:, 0]
            pcm = (pcm * 32768).astype(np.int16)

            result = self.porcupine.process(pcm)
            if result >= 0:
                detected = True

            audio_buffer.extend(pcm)

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_length,
            callback=callback,
        ):
            sd.sleep(timeout_seconds * 1000)

        return detected

    def close(self):
        self.porcupine.delete()
