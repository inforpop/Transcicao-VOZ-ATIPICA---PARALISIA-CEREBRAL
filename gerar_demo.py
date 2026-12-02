"""Gera um áudio sintético de demonstração (vogais com pausas longas, F0 instável e
ritmo lento), imitando características de fala disártrica. Não é voz real."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

SR = 16000
rng = np.random.default_rng(7)


def vogal(dur, f0, formantes, instab=0.04):
    n = int(dur * SR)
    f = f0 * (1 + instab * np.cumsum(rng.normal(0, 0.02, n)) / np.sqrt(n / 50)
              + 0.06 * np.sin(2 * np.pi * 1.5 * np.arange(n) / SR))
    fase = np.cumsum(f) / SR
    pulso = (np.diff(np.floor(fase), prepend=0) > 0).astype(float)
    pulso *= 1 + rng.normal(0, 0.15, n)            # shimmer
    y = pulso
    for F, B in formantes:                          # trato vocal (ressonadores)
        r = np.exp(-np.pi * B / SR)
        y = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * F / SR), r * r], y)
    y = y / (np.abs(y).max() + 1e-12)
    y += 0.06 * rng.normal(0, 1, n)                     # soprosidade
    env = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.04 * SR))
    return y * env * rng.uniform(0.5, 1.0)          # volume irregular


VOGAIS = {"a": [(800, 90), (1200, 110), (2500, 160)], "e": [(500, 80), (1800, 120), (2500, 160)],
          "i": [(300, 60), (2300, 140), (3000, 180)], "o": [(500, 80), (900, 100), (2400, 160)],
          "u": [(320, 60), (800, 100), (2300, 160)]}


def gerar(caminho="amostras/demo_fala_pc.wav"):
    partes = []
    for silaba in "o-i  e-u  te-nho  pa-ra-li-si-a  ce-re-bral".split():
        for s in silaba.split("-"):
            v = [c for c in s if c in VOGAIS][-1]
            partes.append(vogal(rng.uniform(0.18, 0.42), rng.uniform(115, 150), VOGAIS[v]))
            partes.append(np.zeros(int(rng.uniform(0.05, 0.15) * SR)))
        partes.append(np.zeros(int(rng.uniform(0.5, 1.3) * SR)))   # pausa respiratória
    y = np.concatenate(partes)
    y += 0.002 * rng.normal(0, 1, len(y))   # ruído de fundo
    y = y / np.abs(y).max() * 0.8
    wavfile.write(caminho, SR, (y * 32767).astype(np.int16))
    return caminho


if __name__ == "__main__":
    print(gerar())
