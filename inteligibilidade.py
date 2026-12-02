"""
inteligibilidade.py
Confere o que foi dito (frase digitada) com o que o reconhecedor próprio
entendeu: alinhamento palavra a palavra, WER e taxa de acerto.

Autor: Pedro Paulo Ribeiro - www.inforpop.com
"""
import difflib
import re
import unicodedata


# --------------------------------------------------------------------------
# Inteligibilidade: frase esperada x frase reconhecida
# --------------------------------------------------------------------------
NUMEROS = {"zero": "0", "um": "1", "uma": "1", "dois": "2", "duas": "2", "tres": "3", "quatro": "4",
           "cinco": "5", "seis": "6", "sete": "7", "oito": "8", "nove": "9", "dez": "10",
           "vinte": "20", "trinta": "30", "quarenta": "40", "cinquenta": "50", "sessenta": "60"}


def _tokens(texto):
    """Devolve (palavras originais, palavras normalizadas) na mesma ordem."""
    orig = re.findall(r"[^\W_]+", texto)
    norm = []
    for w in orig:
        t = unicodedata.normalize("NFD", w.lower())
        t = "".join(c for c in t if unicodedata.category(c) != "Mn")
        norm.append(NUMEROS.get(t, t))
    return orig, norm


def comparar(esperado, reconhecido):
    """Alinha palavra a palavra (difflib) e calcula WER e inteligibilidade."""
    eo, e = _tokens(esperado)
    ro, r = _tokens(reconhecido)
    sm = difflib.SequenceMatcher(a=e, b=r, autojunk=False)
    ops, acertos, subs, falt, extra = [], 0, 0, 0, 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            acertos += i2 - i1
            ops += [{"tipo": "ok", "palavra": w} for w in eo[i1:i2]]
        elif tag == "replace":
            subs += min(i2 - i1, j2 - j1); falt += max(0, (i2 - i1) - (j2 - j1)); extra += max(0, (j2 - j1) - (i2 - i1))
            ops.append({"tipo": "troca", "palavra": " ".join(eo[i1:i2]), "ouvido": " ".join(ro[j1:j2])})
        elif tag == "delete":
            falt += i2 - i1
            ops += [{"tipo": "faltou", "palavra": w} for w in eo[i1:i2]]
        else:
            extra += j2 - j1
            ops.append({"tipo": "extra", "ouvido": " ".join(ro[j1:j2])})
    n = max(1, len(e))
    wer = (subs + falt + extra) / n
    return {"palavras": len(e), "acertos": acertos, "trocas": subs, "faltaram": falt, "extras": extra,
            "wer": round(wer, 3), "inteligibilidade": round(acertos / n, 3), "ops": ops}
