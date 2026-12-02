"""
analise_classica.py
Computação Clássica: descreve o áudio de uma pessoa com dificuldade na fala
(paralisia cerebral / disartria) usando processamento de sinais com NumPy e SciPy.

Autor: Pedro Paulo Ribeiro - www.inforpop.com
Aviso: a descrição é técnica e de apoio. Não é diagnóstico clínico.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, find_peaks, stft
from math import gcd

SR = 16000                 # taxa de amostragem de trabalho
FRAME = int(0.025 * SR)    # janela de 25 ms
HOP = int(0.010 * SR)      # passo de 10 ms
PAUSA_MIN = 0.25           # pausa mínima considerada (s)


# --------------------------------------------------------------------------
# Leitura do áudio
# --------------------------------------------------------------------------
def _ffmpeg():
    """ffmpeg do sistema ou, se não houver, o binário que vem no pacote imageio-ffmpeg
    (funciona no Windows, Linux, Mac e Heroku sem instalar nada à parte)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def carregar_audio(caminho):
    """Lê WAV direto; outros formatos (mp3, ogg/opus do WhatsApp, m4a) via ffmpeg."""
    if not caminho.lower().endswith(".wav"):
        exe = _ffmpeg()
        if not exe:
            raise RuntimeError("Não foi possível abrir este formato. Rode 'pip install imageio-ffmpeg' "
                               "ou envie um arquivo .wav.")
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", caminho,
                        "-ac", "1", "-ar", str(SR), tmp], check=True)
        caminho = tmp
    sr, x = wavfile.read(caminho)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    pico = np.max(np.abs(x)) or 1.0
    x = x / pico
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    x = x - np.mean(x)
    return x


def _quadros(x):
    n = 1 + max(0, (len(x) - FRAME) // HOP)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return x[idx] * np.hanning(FRAME)[None, :]


# --------------------------------------------------------------------------
# Atributos acústicos
# --------------------------------------------------------------------------
FRAME_F0 = int(0.040 * SR)   # janela de 40 ms para o pitch (cobre 2,8 períodos a 70 Hz)
_JAN = np.hanning(FRAME_F0)
_AC_JAN = np.correlate(_JAN, _JAN, mode="full")[FRAME_F0 - 1:]
_AC_JAN = _AC_JAN / _AC_JAN[0]


def _pitch_quadro(q):
    """F0 por autocorrelação (70-400 Hz), corrigida pela janela (método de Boersma).
    Retorna (f0, força da periodicidade)."""
    q = (q - q.mean()) * _JAN
    ac = np.correlate(q, q, mode="full")[len(q) - 1:]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0] / np.maximum(_AC_JAN, 1e-3)
    lmin, lmax = int(SR / 400), int(SR / 70)
    trecho = ac[lmin:lmax]
    if len(trecho) == 0:
        return 0.0, 0.0
    i = int(np.argmax(trecho))
    r = float(trecho[i])
    return (SR / (i + lmin), r) if r > 0.35 else (0.0, r)


def _segmentos(mascara, t):
    segs, ini = [], None
    for i, v in enumerate(mascara):
        if v and ini is None:
            ini = i
        if not v and ini is not None:
            segs.append((t[ini], t[i - 1] + HOP / SR)); ini = None
    if ini is not None:
        segs.append((t[ini], t[-1] + HOP / SR))
    return segs


def analisar(x):
    dur = len(x) / SR
    Q = _quadros(x)
    t = np.arange(len(Q)) * HOP / SR

    rms = np.sqrt(np.mean(Q ** 2, axis=1)) + 1e-10
    db = 20 * np.log10(rms)
    p10, p95 = np.percentile(db, 10), np.percentile(db, 95)
    limiar = p10 + 0.35 * (p95 - p10)
    if p95 - p10 < 6:          # volume quase constante: usa limiar absoluto
        limiar = -45.0
    fala = db > limiar

    # suaviza a máscara de fala (fecha buracos < pausa mínima)
    segs = _segmentos(fala, t)
    unidos = []
    for s in segs:
        if unidos and s[0] - unidos[-1][1] < PAUSA_MIN:
            unidos[-1] = (unidos[-1][0], s[1])
        else:
            unidos.append(s)
    segs = [s for s in unidos if s[1] - s[0] >= 0.08]
    pausas = [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]

    tempo_fala = sum(b - a for a, b in segs)
    dur_pausas = [b - a for a, b in pausas]

    # pitch, periodicidade, HNR
    xp = np.pad(x, (0, FRAME_F0))
    f0 = np.zeros(len(Q)); forca = np.zeros(len(Q))
    for i in range(len(Q)):
        if fala[i]:
            f0[i], forca[i] = _pitch_quadro(xp[i * HOP: i * HOP + FRAME_F0])
    if (f0 > 0).sum() > 4:                               # remove saltos de oitava
        med = np.median(f0[f0 > 0])
        f0[(f0 < med / 1.6) | (f0 > med * 1.6)] = 0
    voz = f0 > 0
    f0v = f0[voz]
    r = np.clip(forca[voz], 1e-3, 0.999)
    hnr = float(np.mean(10 * np.log10(r / (1 - r)))) if len(r) else 0.0

    # jitter / shimmer aproximados (variação ciclo-a-ciclo entre quadros vozeados)
    # jitter aproximado: só entre quadros vozeados vizinhos
    viz = voz[1:] & voz[:-1]
    if viz.sum() > 2:
        per = np.where(voz, 1 / np.maximum(f0, 1), 0)
        jitter = float(np.mean(np.abs(np.diff(per))[viz]) / np.mean(per[voz]) * 100)
    else:
        jitter = 0.0
    amp = rms[voz]
    shimmer = float(np.mean(np.abs(np.diff(amp))) / np.mean(amp) * 100) if len(amp) > 2 else 0.0

    # núcleos silábicos (picos do envelope de energia) -> velocidade de fala
    env = np.convolve(rms, np.ones(5) / 5, mode="same")
    picos, _ = find_peaks(env * fala, distance=int(0.12 / (HOP / SR)),
                          prominence=0.15 * np.max(env))
    silabas = len(picos)
    taxa = silabas / tempo_fala if tempo_fala > 0 else 0.0

    # espectro
    espec = np.abs(np.fft.rfft(Q, axis=1))
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    centroide = float(np.mean((espec[fala] @ freqs) / (espec[fala].sum(axis=1) + 1e-10))) if fala.any() else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.sign(Q[fala]), axis=1)).mean(axis=1) / 2)) if fala.any() else 0.0

    # espectrograma reduzido para o painel
    _, _, Z = stft(x, fs=SR, nperseg=512, noverlap=352)
    S = 20 * np.log10(np.abs(Z[:128]) + 1e-6)
    passo = max(1, S.shape[1] // 300)
    S = S[:, ::passo]
    S = S.reshape(64, 2, -1).mean(axis=1)
    S = np.clip((S - S.max() + 70) / 70, 0, 1)

    # atributos por trecho de fala (usados também na aba quântica)
    por_seg = []
    for a, b in segs:
        m = (t >= a) & (t < b)
        fm = f0[m & voz]
        por_seg.append({
            "inicio": round(a, 2), "fim": round(b, 2), "duracao": round(b - a, 2),
            "energia_db": round(float(db[m].mean()), 1),
            "f0_medio": round(float(fm.mean()), 1) if len(fm) else 0.0,
            "f0_desvio": round(float(fm.std()), 1) if len(fm) else 0.0,
            "vozeamento": round(float((m & voz).sum() / max(1, m.sum())), 2),
        })

    sub = max(1, len(t) // 600)
    return {
        "duracao": round(dur, 2),
        "tempo_fala": round(tempo_fala, 2),
        "proporcao_fala": round(tempo_fala / dur, 3) if dur else 0,
        "n_segmentos": len(segs),
        "n_pausas": len(pausas),
        "pausa_media": round(float(np.mean(dur_pausas)), 2) if dur_pausas else 0.0,
        "pausa_maior": round(float(np.max(dur_pausas)), 2) if dur_pausas else 0.0,
        "pausas": [{"inicio": round(a, 2), "fim": round(b, 2), "duracao": round(b - a, 2)} for a, b in pausas],
        "f0_medio": round(float(np.mean(f0v)), 1) if len(f0v) else 0.0,
        "f0_desvio": round(float(np.std(f0v)), 1) if len(f0v) else 0.0,
        "f0_min": round(float(np.min(f0v)), 1) if len(f0v) else 0.0,
        "f0_max": round(float(np.max(f0v)), 1) if len(f0v) else 0.0,
        "jitter": round(jitter, 2),
        "shimmer": round(shimmer, 2),
        "hnr": round(hnr, 1),
        "silabas": silabas,
        "taxa_silabas": round(taxa, 2),
        "centroide": round(centroide, 0),
        "zcr": round(zcr, 3),
        "intensidade_media": round(float(db[fala].mean()), 1) if fala.any() else 0.0,
        "intensidade_desvio": round(float(db[fala].std()), 1) if fala.any() else 0.0,
        "segmentos": por_seg,
        "series": {
            "t": [round(v, 2) for v in t[::sub]],
            "db": [round(float(v), 1) for v in db[::sub]],
            "f0": [round(float(v), 1) if v > 0 else None for v in f0[::sub]],
            "onda": [round(float(v), 3) for v in x[::max(1, len(x) // 1500)]],
            "limiar": round(float(limiar), 1),
        },
        "espectrograma": np.round(S, 2).tolist(),
    }


# --------------------------------------------------------------------------
# Descrição em linguagem natural
# --------------------------------------------------------------------------
def _nivel(v, baixo, alto, txt):
    return txt[0] if v < baixo else (txt[2] if v > alto else txt[1])


def descrever(a):
    """Gera a descrição textual do áudio com base nos atributos."""
    d = []
    if a["tempo_fala"] == 0:
        return ([f"O áudio tem {a['duracao']} s e não contém fala detectável "
                 "(silêncio ou volume muito baixo). Grave mais perto do microfone e tente de novo."],
                0, "sem fala detectada")
    d.append(f"O áudio tem {a['duracao']} s, com {a['tempo_fala']} s de fala "
             f"({a['proporcao_fala']*100:.0f}% do tempo) " + (f"distribuídos em {a['n_segmentos']} trechos." if a['n_segmentos'] != 1 else "em um único trecho."))

    ritmo = _nivel(a["taxa_silabas"], 3.0, 5.5, ["lento", "dentro da faixa usual", "rápido"])
    d.append(f"A velocidade estimada é de {a['taxa_silabas']} sílabas por segundo ({a['silabas']} núcleos silábicos), "
             f"um ritmo {ritmo} (a fala espontânea típica fica entre 3 e 5,5 sílabas/s).")

    if a["n_pausas"]:
        if a["n_pausas"] > 1:
            frase = (f"Foram encontradas {a['n_pausas']} pausas, com duração média de {a['pausa_media']} s "
                     f"e a maior de {a['pausa_maior']} s. ")
        else:
            frase = f"Foi encontrada 1 pausa, de {a['pausa_maior']} s. "
        frase += ("Pausas longas podem indicar pausas para respiração ou para planejar a articulação."
                  if a["pausa_media"] > 0.6 else
                  "As pausas são curtas, com fluxo de fala relativamente contínuo.")
        d.append(frase)
    else:
        d.append("Não houve pausas acima de 0,25 s.")

    if a["f0_medio"]:
        cv = a["f0_desvio"] / a["f0_medio"] * 100
        entonacao = _nivel(cv, 8, 25, ["monótona (pouca variação de altura)",
                                       "com variação habitual",
                                       "com grande oscilação de altura"])
        d.append(f"A frequência fundamental média é {a['f0_medio']} Hz (de {a['f0_min']} a {a['f0_max']} Hz), "
                 f"e a voz apresenta entonação {entonacao}.")
    else:
        d.append("Não foi possível estimar a altura da voz (poucos trechos vozeados).")

    qual = []
    if a["jitter"] > 2.0: qual.append("instabilidade na frequência (jitter elevado)")
    if a["shimmer"] > 15: qual.append("variação de intensidade entre ciclos (shimmer elevado)")
    if a["hnr"] < 7: qual.append("componente de ruído/soprosidade (HNR baixo)")
    d.append(f"Qualidade vocal: jitter {a['jitter']}%, shimmer {a['shimmer']}%, HNR {a['hnr']} dB. "
             + ("Há sinais de " + ", ".join(qual) + "." if qual else "Os indicadores estão em faixa estável."))

    d.append(f"A intensidade média dos trechos de fala é {a['intensidade_media']} dBFS, "
             f"com variação de {a['intensidade_desvio']} dB "
             + ("(volume irregular)." if a["intensidade_desvio"] > 8 else "(volume razoavelmente constante)."))

    sinais = sum([a["taxa_silabas"] < 3.0, a["pausa_media"] > 0.6, a["jitter"] > 2.0,
                  a["shimmer"] > 15, a["hnr"] < 7, a["intensidade_desvio"] > 8])
    perfil = ["fala fluente", "leves irregularidades", "irregularidades moderadas",
              "padrão compatível com disartria acentuada"][min(3, (sinais + 1) // 2)]
    d.append(f"Resumo: {sinais} de 6 marcadores acústicos alterados, perfil de {perfil}. "
             "Essa leitura é técnica e de apoio, e não substitui a avaliação de um fonoaudiólogo.")
    return d, sinais, perfil
