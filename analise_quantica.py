"""
analise_quantica.py
Computação Quântica: simulador de vetor de estado em NumPy (sem dependências
externas, roda no Heroku) aplicado aos atributos da fala.

1) Circuito de 5 qubits: codifica 4 marcadores da fala por ângulo (RY) e
   entrelaça com um qubit de leitura via rotações controladas (CRY); mede a probabilidade de "esforço na fala".
2) Kernel quântico (fidelidade |<ψ(x)|ψ(y)>|²): compara cada trecho de fala
   com uma referência de fala fluente.
3) Algoritmo de Grover: busca a pausa mais longa entre até 16 pausas.

Autor: Pedro Paulo Ribeiro - www.inforpop.com
"""
import numpy as np

I2 = np.eye(2)
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]])


def RY(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])


def RZ(t):
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]])


class Circuito:
    """Simulador de vetor de estado. Qubit 0 = bit mais significativo."""

    def __init__(self, n):
        self.n = n
        self.psi = np.zeros(2 ** n, dtype=complex); self.psi[0] = 1
        self.log = []

    def porta(self, U, q, nome):
        ops = [U if k == q else I2 for k in range(self.n)]
        M = ops[0]
        for o in ops[1:]:
            M = np.kron(M, o)
        self.psi = M @ self.psi
        self.log.append(f"{nome}(q{q})")
        return self

    def cnot(self, c, t):
        novo = self.psi.copy()
        for i in range(2 ** self.n):
            if (i >> (self.n - 1 - c)) & 1:
                j = i ^ (1 << (self.n - 1 - t))
                novo[i] = self.psi[j]
        self.psi = novo
        self.log.append(f"CNOT(q{c}→q{t})")
        return self

    def probs(self):
        return np.abs(self.psi) ** 2

    def cry(self, c, t, theta):
        """RY(theta) no qubit t, controlado pelo qubit c."""
        U = RY(theta)
        novo = self.psi.copy()
        bt = 1 << (self.n - 1 - t)
        for i in range(2 ** self.n):
            if (i >> (self.n - 1 - c)) & 1 and not (i & bt):
                a0, a1 = self.psi[i], self.psi[i | bt]
                novo[i] = U[0, 0] * a0 + U[0, 1] * a1
                novo[i | bt] = U[1, 0] * a0 + U[1, 1] * a1
        self.psi = novo
        self.log.append(f"CRY({theta:.2f}; q{c}→q{t})")
        return self

    def prob_qubit(self, q):
        p = self.probs()
        return float(sum(p[i] for i in range(len(p)) if (i >> (self.n - 1 - q)) & 1))


# --------------------------------------------------------------------------
def normalizar_marcadores(a):
    """Leva 4 marcadores para [0,1]; 1 = mais distante da fala fluente."""
    lent = np.clip((4.0 - a["taxa_silabas"]) / 3.0, 0, 1)
    paus = np.clip(a["pausa_media"] / 1.5, 0, 1)
    inst = np.clip((a["jitter"] / 4.0 + a["shimmer"] / 30.0) / 2, 0, 1)
    ruid = np.clip((15 - a["hnr"]) / 15, 0, 1)
    return np.array([lent, paus, inst, ruid])


# Pesos dos marcadores (somam 1): lentidão, pausas, instabilidade, ruído
PESOS = np.array([0.35, 0.25, 0.25, 0.15])


def circuito_esforco(v):
    """q0..q3 = marcadores (codificação por ângulo); q4 = qubit de leitura.
    Cada marcador gira o qubit de leitura por CRY(π·peso), entrelaçando-os.
    Com todos os marcadores em 1 a rotação total é π e o leitor vai a |1⟩."""
    c = Circuito(5)
    for q in range(4):
        c.porta(RY(np.pi * v[q]), q, f"RY({np.pi*v[q]:.2f})")
    for q in range(4):
        c.cry(q, 4, np.pi * PESOS[q])
    return c


def estado_trecho(f):
    """Codificação de um trecho (energia, F0, variação de F0, vozeamento) em 4 qubits."""
    v = np.array([
        np.clip((f["energia_db"] + 60) / 60, 0, 1),
        np.clip(f["f0_medio"] / 300, 0, 1),
        np.clip(f["f0_desvio"] / 60, 0, 1),
        np.clip(f["vozeamento"], 0, 1),
    ])
    c = Circuito(4)
    for q in range(4):
        c.porta(H, q, "H").porta(RZ(np.pi * v[q]), q, "RZ").porta(RY(np.pi * v[q]), q, "RY")
    for q in range(3):
        c.cnot(q, q + 1)
    return c.psi, v


REFERENCIA = {"energia_db": -18, "f0_medio": 160, "f0_desvio": 22, "vozeamento": 0.75}


def kernel_quantico(segmentos):
    ref, vr = estado_trecho(REFERENCIA)
    out = []
    for i, f in enumerate(segmentos[:24]):
        psi, v = estado_trecho(f)
        fid = float(np.abs(np.vdot(ref, psi)) ** 2)
        cos = float(v @ vr / (np.linalg.norm(v) * np.linalg.norm(vr) + 1e-12))
        out.append({"trecho": i + 1, "inicio": f["inicio"], "fidelidade": round(fid, 3),
                    "cosseno_classico": round(cos, 3)})
    return out


def grover(valores):
    """Busca o índice do maior valor com Grover (oráculo marca o alvo)."""
    N = len(valores)
    if N < 2:
        return None
    n = max(2, int(np.ceil(np.log2(N))))   # mínimo 2 qubits: com N=2 o Grover não amplifica
    M = 2 ** n
    alvo = int(np.argmax(valores))
    psi = np.ones(M) / np.sqrt(M)
    k = int(np.floor(np.pi / 4 * np.sqrt(M)))
    hist = [round(float(psi[alvo] ** 2), 3)]
    for _ in range(k):
        psi[alvo] *= -1                      # oráculo
        psi = 2 * psi.mean() - psi           # difusor (inversão em torno da média)
        hist.append(round(float(psi[alvo] ** 2), 3))
    return {"n_qubits": n, "espaco": M, "iteracoes": k, "alvo": alvo,
            "prob_final": hist[-1], "evolucao": hist,
            "probs": [round(float(p), 3) for p in psi ** 2],
            "consultas_classicas": N, "consultas_quanticas": k}


def analisar_quantico(a):
    v = normalizar_marcadores(a)
    c = circuito_esforco(v)
    p_esforco = c.prob_qubit(4)
    probs = c.probs()
    estados = [{"estado": format(i, "05b"), "p": round(float(p), 4)} for i, p in enumerate(probs)]
    classico = float(np.dot(v, PESOS))   # combinação linear equivalente

    pausas = [p["duracao"] for p in a["pausas"]][:16]
    g = grover(pausas)
    if g and g["alvo"] < len(a["pausas"]):
        g["pausa"] = a["pausas"][g["alvo"]]

    nivel = ("baixo" if p_esforco < 0.35 else "moderado" if p_esforco < 0.6 else "alto")
    texto = [
        f"Os marcadores foram codificados em 4 qubits (mais 1 qubit de leitura): lentidão={v[0]:.2f}, pausas={v[1]:.2f}, "
        f"instabilidade={v[2]:.2f}, ruído={v[3]:.2f}.",
        f"Após as rotações controladas (que entrelaçam marcadores e leitor), a probabilidade de medir |1⟩ no qubit de leitura "
        f"é {p_esforco:.1%}, o que indica esforço {nivel} na produção da fala "
        f"(o modelo clássico linear equivalente dá {classico:.1%}).",
    ]
    if g:
        texto.append(f"O algoritmo de Grover localizou a pausa mais longa (n.º {g['alvo']+1}) com "
                     f"{g['iteracoes']} consulta(s) ao oráculo e {g['prob_final']:.1%} de probabilidade, "
                     f"contra {g['consultas_classicas']} consultas numa busca clássica sequencial.")
    texto.append("Tudo roda num simulador de vetor de estado em NumPy. O mesmo circuito pode ser "
                 "levado para Qiskit/IBM Quantum sem mudar a lógica.")
    return {
        "marcadores": [round(float(x), 3) for x in v],
        "p_esforco": round(p_esforco, 4), "nivel": nivel, "classico": round(classico, 4),
        "estados": estados, "portas": c.log, "kernel": kernel_quantico(a["segmentos"]),
        "grover": g, "texto": texto,
    }
