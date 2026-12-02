"""
reconhecedor.py
Reconhecedor de fala PRÓPRIO, treinado com a voz do usuário (sem Google, sem
modelos de terceiros). Funciona com vocabulário fechado: palavras ou frases
que a pessoa gravou de 3 a 5 vezes.

Computação Clássica
  - MFCC (coeficientes cepstrais em escala Mel) implementados em NumPy/SciPy;
  - DTW (Dynamic Time Warping): alinha falas de velocidades diferentes, o que é
    essencial na fala disártrica, e mede a distância entre elas;
  - kernel RBF sobre um vetor-resumo de cada fala (comparação com o quântico).

Computação Quântica
  - o mesmo vetor-resumo é codificado em 6 qubits (mapa de atributos com
    re-upload de dados e entrelaçamento ZZ); a semelhança entre duas falas é a
    fidelidade |<ψ(x)|ψ(y)>|² entre os estados (kernel quântico).

Autor: Pedro Paulo Ribeiro - www.inforpop.com
"""
import io
import os
import threading

import numpy as np
from scipy.fft import dct

SR = 16000
FRAME, HOP, NFFT, NMEL, NCEP = 400, 160, 512, 26, 13
N_SEG, N_COEF = 3, 4          # vetor-resumo: 3 partes da fala x 4 coeficientes = 12
N_QUBITS = 6


# ==========================================================================
# Atributos: MFCC
# ==========================================================================
def _banco_mel():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(60), mel(7600), NMEL + 2))
    bins = np.floor((NFFT + 1) * pts / SR).astype(int)
    fb = np.zeros((NMEL, NFFT // 2 + 1))
    for m in range(1, NMEL + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        for k in range(a, b):
            fb[m - 1, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[m - 1, k] = (c - k) / max(1, c - b)
    return fb


_FB = _banco_mel()
_JAN = np.hamming(FRAME)


def aparar(x, margem=0.05):
    """Remove o silêncio do início e do fim."""
    n = 1 + max(0, (len(x) - FRAME) // HOP)
    rms = np.array([np.sqrt(np.mean(x[i * HOP:i * HOP + FRAME] ** 2)) for i in range(n)]) + 1e-10
    db = 20 * np.log10(rms)
    p10, p95 = np.percentile(db, 10), np.percentile(db, 95)
    lim = p10 + 0.3 * (p95 - p10) if p95 - p10 > 6 else -45
    voz = np.where(db > lim)[0]
    if len(voz) == 0:
        return x
    m = int(margem * SR)
    return x[max(0, voz[0] * HOP - m): min(len(x), voz[-1] * HOP + FRAME + m)]


def mfcc(x):
    """Matriz (quadros x 39): 13 MFCC + deltas + delta-deltas, com normalização
    de média e variância (CMVN), que reduz o efeito do microfone e do volume."""
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])                 # pré-ênfase
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * _JAN, NFFT)) ** 2 / NFFT
    E = np.log(P @ _FB.T + 1e-10)
    C = dct(E, type=2, axis=1, norm="ortho")[:, :NCEP]
    d1 = np.gradient(C, axis=0) if n > 1 else np.zeros_like(C)
    d2 = np.gradient(d1, axis=0) if n > 1 else np.zeros_like(C)
    F = np.hstack([C, d1, d2])
    return (F - F.mean(0)) / (F.std(0) + 1e-8)


def fracao_vozeada(x):
    """Fração de quadros com voz (periodicidade). Ruído fica perto de zero."""
    from analise_classica import _pitch_quadro, FRAME_F0
    fr = [x[i:i + FRAME_F0] for i in range(0, len(x) - FRAME_F0, HOP * 2)]
    return float(np.mean([_pitch_quadro(f)[0] > 0 for f in fr])) if fr else 0.0


def resumo(F):
    """Vetor fixo de 12 números: média dos coeficientes 1-4 em cada terço da fala."""
    partes = np.array_split(F[:, 1:1 + N_COEF], N_SEG)
    return np.concatenate([p.mean(0) if len(p) else np.zeros(N_COEF) for p in partes])


# ==========================================================================
# Clássico: DTW
# ==========================================================================
def _dtw_dir(A, B):
    """DTW com passos (1,0), (1,1), (1,2): cada linha só depende da anterior,
    então o cálculo é vetorizado por linha. Normalizado pelo tamanho de A."""
    n, m = len(A), len(B)
    if m > 2 * n + 1:
        return np.inf
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    D = np.full(m, np.inf)
    D[0] = C[0, 0]
    for i in range(1, n):
        ant = D
        cand = ant.copy()                                   # (1,0)
        cand[1:] = np.minimum(cand[1:], ant[:-1])           # (1,1)
        cand[2:] = np.minimum(cand[2:], ant[:-2])           # (1,2)
        D = C[i] + cand
    return D[-1] / n


def dtw(A, B):
    d = [v for v in (_dtw_dir(A, B), _dtw_dir(B, A)) if np.isfinite(v)]
    return float(np.mean(d)) if d else np.inf


# ==========================================================================
# Quântico: mapa de atributos em 6 qubits e kernel de fidelidade
# ==========================================================================
def _aplica1(psi, U, q, n):
    psi = psi.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
    return psi.reshape(-1)


def _cnot(psi, c, t, n):
    psi = psi.reshape([2] * n).copy()
    sl = [slice(None)] * n
    sl[c] = 1
    sub = psi[tuple(sl)]
    eixo = t if t < c else t - 1
    psi[tuple(sl)] = np.flip(sub, axis=eixo)
    return psi.reshape(-1)


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]])


_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def estado_quantico(v, camadas=1, escala=0.5):
    """v: 12 valores padronizados -> estado de 6 qubits (64 amplitudes).
    Cada qubit recebe 2 atributos (RZ, RY); depois entrelaçamento ZZ em anel.
    Inspirado nos mapas de atributos de Havlíček et al. (2019). A escala 0,5 e
    1 camada foram escolhidas por validação: estados muito "espalhados" deixam
    todas as fidelidades perto de zero e o kernel perde o poder de separar."""
    n = N_QUBITS
    ang = np.pi / (1 + np.exp(-escala * v))                           # (−∞,∞) -> (0, π)
    psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1
    for _ in range(camadas):
        for q in range(n):
            psi = _aplica1(psi, _H, q, n)
            psi = _aplica1(psi, _rz(2 * ang[2 * q]), q, n)
            psi = _aplica1(psi, _ry(ang[2 * q + 1]), q, n)
        for q in range(n):                                   # ZZ(φ) = CNOT · RZ · CNOT
            t = (q + 1) % n
            phi = (np.pi - ang[2 * q]) * (np.pi - ang[2 * t])
            psi = _cnot(psi, q, t, n)
            psi = _aplica1(psi, _rz(phi), t, n)
            psi = _cnot(psi, q, t, n)
    return psi


def kernel_quantico(Psi1, Psi2):
    return np.abs(Psi1.conj() @ Psi2.T) ** 2


def kernel_rbf(V1, V2, gama=None):
    d2 = ((V1[:, None, :] - V2[None, :, :]) ** 2).sum(-1)
    gama = gama or 1.0 / V1.shape[1]
    return np.exp(-gama * d2)


# ==========================================================================
# Modelo (vocabulário do usuário)
# ==========================================================================
class ModeloVoz:
    def __init__(self, pasta):
        self.pasta = pasta
        self.arq = os.path.join(pasta, "modelo_voz.npz")
        self.trava = threading.Lock()
        self.rotulos, self.feats = [], []
        self.carregar()

    # ---------- persistência ----------
    def carregar(self, dados=None):
        fonte = io.BytesIO(dados) if dados else (self.arq if os.path.exists(self.arq) else None)
        self.rotulos, self.feats = [], []
        if fonte is None:
            return
        try:
            z = np.load(fonte, allow_pickle=False)
            rotulos = z["rotulos"]
        except Exception:
            raise ValueError("arquivo não é um modelo_voz.npz válido")
        self.rotulos = [str(r) for r in rotulos]
        self.feats = [z[f"f{i}"].astype(np.float32) for i in range(len(self.rotulos))]

    def bytes_npz(self):
        buf = io.BytesIO()
        arrs = {f"f{i}": f.astype(np.float16) for i, f in enumerate(self.feats)}
        np.savez_compressed(buf, rotulos=np.array(self.rotulos, dtype=str), **arrs)
        return buf.getvalue()

    def salvar(self):
        os.makedirs(self.pasta, exist_ok=True)
        with open(self.arq, "wb") as f:
            f.write(self.bytes_npz())

    def importar(self, dados):
        with self.trava:
            antes = (self.rotulos, self.feats)
            try:
                self.carregar(dados)
            except Exception:
                self.rotulos, self.feats = antes
                raise
            self.salvar()

    # ---------- edição ----------
    def adicionar(self, rotulo, x):
        rotulo = " ".join(rotulo.strip().split())
        if not rotulo:
            raise ValueError("Informe a palavra ou frase.")
        y = aparar(x)
        if len(y) < 0.15 * SR:
            raise ValueError("Gravação curta demais ou sem fala.")
        F = mfcc(y).astype(np.float32)
        with self.trava:
            self.rotulos.append(rotulo)
            self.feats.append(F)
            self.salvar()
        return round(len(y) / SR, 2)

    def remover(self, rotulo, indice=None):
        with self.trava:
            pos = [i for i, r in enumerate(self.rotulos) if r == rotulo]
            if indice is not None:
                pos = pos[indice:indice + 1]
            for i in sorted(pos, reverse=True):
                del self.rotulos[i]; del self.feats[i]
            self.salvar()

    def resumo_vocab(self):
        cont = {}
        for r in self.rotulos:
            cont[r] = cont.get(r, 0) + 1
        return {"frases": [{"rotulo": r, "amostras": n} for r, n in cont.items()],
                "total": len(self.rotulos), "pronto": len(cont) >= 1}

    def frases(self):
        return list(dict.fromkeys(self.rotulos))

    # ---------- base para os kernels ----------
    def _base(self):
        V = np.array([resumo(F) for F in self.feats])
        mu, sd = V.mean(0), V.std(0) + 1e-6
        return V, mu, sd

    # ---------- reconhecimento ----------
    def reconhecer(self, x, topo=5):
        if not self.feats:
            return None
        y = aparar(x)
        F = mfcc(y)
        labels = self.frases()

        # --- clássico: DTW (1-NN por frase) ---
        dist = np.array([dtw(F, G) for G in self.feats])
        por_frase = {r: float(np.min(dist[[i for i, l in enumerate(self.rotulos) if l == r]])) for r in labels}
        ordem = sorted(por_frase, key=por_frase.get)
        d = np.array([por_frase[r] for r in ordem])
        tau = max(0.02, 0.05 * d[0]) if np.isfinite(d[0]) else 1
        conf = np.exp(-(d - d[0]) / tau); conf = conf / conf.sum()
        lim = self.limiar_rejeicao()
        margem = float(d[1] / d[0]) if len(d) > 1 and d[0] > 0 else None
        voz = fracao_vozeada(y)
        motivo = None
        if voz < 0.2:
            motivo = "quase não há voz (ruído ou silêncio)"
        elif lim and d[0] > lim:
            motivo = "distante de todas as frases treinadas"
        elif margem is not None and margem < 1.05:
            motivo = "equidistante de várias frases (ambíguo)"
        classico = {
            "frase": ordem[0], "distancia": round(float(d[0]), 3),
            "confianca": round(float(conf[0]), 3), "limiar": round(lim, 3) if lim else None,
            "fora_do_vocabulario": motivo is not None, "motivo": motivo,
            "margem": round(margem, 3) if margem else None, "vozeamento": round(voz, 2),
            "candidatos": [{"frase": r, "distancia": round(float(v), 3), "confianca": round(float(c), 3)}
                           for r, v, c in list(zip(ordem, d, conf))[:topo]],
        }

        # --- vetor-resumo: RBF (clássico) e kernel quântico ---
        V, mu, sd = self._base()
        z = (resumo(F) - mu) / sd
        Z = (V - mu) / sd
        Krbf = kernel_rbf(z[None, :], Z)[0]
        psi = estado_quantico(z)
        Psi = np.array([estado_quantico(v) for v in Z])
        Kq = kernel_quantico(psi[None, :], Psi)[0]

        def agrega(K):
            s = {r: float(np.mean(np.sort(K[[i for i, l in enumerate(self.rotulos) if l == r]])[-2:])) for r in labels}
            o = sorted(s, key=s.get, reverse=True)
            return o, s

        oq, sq = agrega(Kq)
        orb, srb = agrega(Krbf)
        quantico = {
            "frase": oq[0], "fidelidade": round(sq[oq[0]], 3), "n_qubits": N_QUBITS,
            "candidatos": [{"frase": r, "fidelidade": round(sq[r], 3), "rbf": round(srb[r], 3)} for r in oq[:topo]],
            "rbf_frase": orb[0],
            "concorda_dtw": oq[0] == classico["frase"],
            "amplitudes": [round(float(a), 4) for a in np.abs(psi) ** 2],
        }
        return {"duracao": round(len(y) / SR, 2), "classico": classico, "quantico": quantico}

    def reconhecer_trechos(self, x, segmentos):
        """Reconhece cada trecho de fala separado por pausas (palavras isoladas)."""
        out = []
        for s in segmentos:
            if s["duracao"] < 0.15:
                continue
            seg = x[int(s["inicio"] * SR): int(s["fim"] * SR)]
            r = self.reconhecer(seg, topo=3)
            if r:
                r["inicio"] = s["inicio"]
                out.append(r)
        return out

    # ---------- calibração e avaliação ----------
    def _dist_matriz(self):
        n = len(self.feats)
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                M[i, j] = M[j, i] = dtw(self.feats[i], self.feats[j])
        return M

    def limiar_rejeicao(self):
        """Distância acima da qual a fala é considerada fora do vocabulário:
        1,15 x a maior distância entre gravações da mesma frase."""
        intra = []
        for r in self.frases():
            idx = [i for i, l in enumerate(self.rotulos) if l == r]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    intra.append(dtw(self.feats[idx[a]], self.feats[idx[b]]))
        return 1.15 * float(np.max(intra)) if intra else None

    def avaliar(self):
        """Validação deixando-um-de-fora (leave-one-out): cada gravação é
        reconhecida usando só as demais. Compara DTW, RBF e kernel quântico."""
        n = len(self.feats)
        frases = self.frases()
        validas = [i for i in range(n) if self.rotulos.count(self.rotulos[i]) >= 2]
        if len(frases) < 2 or not validas:
            return {"erro": "Grave pelo menos 2 frases diferentes, com 2 ou mais amostras cada."}
        D = self._dist_matriz()
        V, mu, sd = self._base()
        Z = (V - mu) / sd
        Kr = kernel_rbf(Z, Z)
        Psi = np.array([estado_quantico(v) for v in Z])
        Kq = kernel_quantico(Psi, Psi)
        rot = np.array(self.rotulos)

        def prever(i, S, maior):
            outros = np.array([j for j in range(n) if j != i])
            melhor, val = None, None
            for r in frases:
                js = outros[rot[outros] == r]
                if not len(js):
                    continue
                v = S[i, js]
                score = np.mean(np.sort(v)[-2:]) if maior else np.min(v)
                if val is None or (score > val if maior else score < val):
                    melhor, val = r, score
            return melhor

        res = {}
        for nome, S, maior in (("dtw", D, False), ("rbf", Kr, True), ("quantico", Kq, True)):
            pred = [prever(i, S, maior) for i in validas]
            certos = [p == rot[i] for p, i in zip(pred, validas)]
            conf = {}
            for p, i in zip(pred, validas):
                conf.setdefault(rot[i], {}).setdefault(p, 0)
                conf[rot[i]][p] += 1
            res[nome] = {"acuracia": round(float(np.mean(certos)), 3), "acertos": int(sum(certos)),
                         "total": len(validas), "confusao": conf}
        res["frases"] = frases
        return res
