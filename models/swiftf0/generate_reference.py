#!/usr/bin/env python3
"""Writes the SwiftF0 reference fixtures with the published ONNX model.

Usage:
    python3 generate_reference.py path/to/model.onnx

model.onnx is runs/seed1/model.onnx of github.com/lars76/swift-f0-training at
a3095d23d79097ed7f5fad59d1cb2e2a826501a8. Needs numpy and onnxruntime.

swiftf0_reference_audio.f32 is synthetic: a steady tone, a harmonic glide, a
soft tone in noise, noise, silence and a high tone. The two output files hold a
(pitch in Hz, confidence) float32 pair per frame, for that audio and for the
speech excerpt of ../hubert_phoneme.

The network amplifies float32 rounding in near silent spectral rows, so no two
float32 implementations agree exactly. On the synthetic audio, against double
precision PyTorch, the worst pitched frame differed by 12.9 cents for this ONNX
file and 7.1 for PyTorch in float32, with medians below 0.1 cent. The test's
tolerances are set by that spread.
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

RATE = 16000
HERE = Path(__file__).resolve().parent


def reference_audio():
    rng = np.random.default_rng(7)

    def times(seconds):
        return np.arange(int(seconds * RATE)) / RATE

    def glide(seconds, low, high):
        t = times(seconds)
        phase = 2 * np.pi * np.cumsum(low * (high / low) ** (t / seconds)) / RATE
        return sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.2

    parts = [
        0.5 * np.sin(2 * np.pi * 220.0 * times(0.6)),
        glide(1.2, 80.0, 900.0),
        0.05 * np.sin(2 * np.pi * 330.0 * times(0.5)) + 0.01 * rng.standard_normal(int(0.5 * RATE)),
        0.2 * rng.standard_normal(int(0.4 * RATE)),
        np.zeros(int(0.3 * RATE)),
        0.3 * np.sin(2 * np.pi * 1500.0 * times(0.4)),
        0.3 * np.sin(2 * np.pi * 55.0 * times(0.5))[:-77],
    ]
    return np.concatenate(parts).astype(np.float32)


def run(session, audio):
    pitch, confidence = session.run(None, {
        'audio': audio[None],
        'fmin': np.asarray(46.875, np.float32),
        'fmax': np.asarray(2093.75, np.float32),
    })
    return np.stack([pitch[0].astype(np.float32), confidence[0]], axis=1)


def main(arguments):
    session = ort.InferenceSession(arguments[0], providers=['CPUExecutionProvider'])
    audio = reference_audio()
    audio.tofile(HERE / 'swiftf0_reference_audio.f32')
    run(session, audio).tofile(HERE / 'swiftf0_reference_output.f32')
    speech = np.fromfile(HERE.parent / 'hubert_phoneme' / 'hubert_speech_audio.f32', np.float32)
    run(session, speech).tofile(HERE / 'swiftf0_speech_output.f32')
    print(len(audio), 'synthetic and', len(speech), 'speech samples')


if __name__ == '__main__':
    main(sys.argv[1:])
