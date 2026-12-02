# 🗣️ Descrição de Áudio de Fala com Paralisia Cerebral
### Python + Flask · Computação Clássica × Computação Quântica · Reconhecedor próprio da voz · 100% offline · Heroku

📞 Meus Contatos: [www.inforpop.com](https://www.inforpop.com)
📱 WhatsApp: [55 21 99961-8643](https://wa.me/5521999618643)
✉️ Email: [inforpop@hotmail.com](mailto:inforpop@hotmail.com)
🔗 LinkedIn: [Pedro Paulo Ribeiro](https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/) (https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/)

---

## O que o projeto faz

Você envia o áudio de uma pessoa com dificuldade na fala (disartria associada à
paralisia cerebral). O sistema mede o sinal e **descreve o áudio em português**:
ritmo, pausas, altura e estabilidade da voz, intensidade e qualidade vocal.
O painel tem duas abas.

| Aba | O que faz |
|---|---|
| 🖥️ **Computação Clássica** | Processamento de sinais com NumPy/SciPy: detecção de fala e pausas, F0 por autocorrelação (corrigida pela janela), jitter, shimmer, HNR, núcleos silábicos (sílabas/s), centroide espectral e espectrograma. Gera a descrição textual e o perfil (0 a 6 marcadores alterados). |
| 🎙️ **Treinar minha voz** | Você grava as suas palavras e frases (3 a 5 vezes cada). O **reconhecedor próprio** aprende o **seu** jeito de falar: MFCC + DTW no clássico e kernel quântico de 6 qubits no quântico. Tem avaliação clássico × quântico, exportação e importação do modelo. |
| ⚛️ **Computação Quântica** | Simulador de vetor de estado em NumPy (5 qubits). Codifica 4 marcadores da fala por ângulo (RY) e os entrelaça com um qubit de leitura via rotações controladas (CRY), o que dá a probabilidade de "esforço na fala". Também calcula um **kernel quântico** (fidelidade) por trecho e usa o **algoritmo de Grover** para achar a pausa mais longa. Cada resultado vem comparado ao equivalente clássico. |

> ⚠️ Ferramenta técnica e educativa. **Não é diagnóstico** e não substitui a
> avaliação de um fonoaudiólogo.

## Estrutura

```
voz-pc/
├── app.py                 # Flask: rotas /, /analisar, /demo, /saude
├── analise_classica.py    # atributos acústicos + descrição em texto
├── analise_quantica.py    # simulador quântico, circuito, kernel e Grover
├── reconhecedor.py        # reconhecedor próprio: MFCC, DTW, RBF e kernel quântico
├── inteligibilidade.py    # confere o que foi dito x o que foi reconhecido
├── gerar_demo.py          # gera o áudio sintético de demonstração
├── amostras/demo_fala_pc.wav
├── templates/index.html   # dashboard (abas, gráficos Chart.js, cabeçalho de contatos)
├── requirements.txt
├── Procfile               # gunicorn
├── .python-version        # versão do Python no Heroku
└── app.json
```

## Rodar no computador

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Abra http://127.0.0.1:5000 e clique em **Usar áudio de demonstração** ou envie
seu áudio. **WAV, M4A, MP3 e OGG (WhatsApp) funcionam sem instalar nada:** o
navegador converte o arquivo para WAV antes de enviar. Se algum navegador não
conseguir decodificar, o servidor usa o ffmpeg do pacote `imageio-ffmpeg`, que já
está no requirements.txt.

## Implantar no Heroku

```bash
heroku login
cd voz-pc
git init && git add . && git commit -m "Descrição de fala PC - clássica x quântica"
heroku create voz-pc-inforpop            # escolha um nome livre

heroku buildpacks:add heroku/python

git push heroku main                     # ou: git push heroku master
heroku ps:scale web=1
heroku open
```
Logs: `heroku logs --tail` · Teste rápido: `https://SEU-APP.herokuapp.com/saude`

O buildpack `apt` não é mais necessário: o `imageio-ffmpeg` já traz o ffmpeg.

## Reconhecedor próprio (treinado com a sua voz)

Os reconhecedores prontos foram treinados com fala típica. Este aqui aprende **com você**:

1. Abra a aba **🎙️ Treinar minha voz**, digite uma palavra ou frase e clique em **Gravar**
   (ou envie um arquivo). Repita de 3 a 5 vezes cada frase.
2. Clique em **Avaliar o modelo**: cada gravação é reconhecida usando só as demais, e você
   vê a acurácia do **DTW (clássico)**, do **RBF (clássico)** e do **kernel quântico**.
3. Na análise de um áudio, a fala é comparada com o vocabulário:
   - **Clássico:** 13 MFCC + deltas (39 atributos a cada 10 ms) e **DTW**, que alinha falas
     de velocidades diferentes. O resultado traz confiança, candidatas e **rejeição** do que
     estiver fora do vocabulário (ruído, frase não treinada ou resultado ambíguo).
   - **Quântico:** um resumo de 12 números da fala vira um estado de **6 qubits** (RZ/RY +
     entrelaçamento ZZ), e a semelhança é a fidelidade |⟨ψ(x)|ψ(y)⟩|².
   - Marque **"palavras separadas por pausa"** para reconhecer cada trecho como uma palavra.
4. **Exporte o modelo (.npz)**. No Heroku, os arquivos do servidor são apagados quando o app
   reinicia; importe o modelo de novo quando precisar. Em outro local, defina a pasta com
   `MODELO_VOZ_DIR`.

Ele reconhece só o vocabulário treinado: é próprio para comandos e frases do dia a dia, não para ditado livre.

## Conferência do reconhecimento

Em **"O que foi dito"**, digite a frase real antes de analisar (ou depois, no cartão
**Conferência**). O app compara com o que o reconhecedor próprio entendeu, palavra por
palavra, e mostra a taxa de **acerto** e o **WER**.

## Como os marcadores são lidos

| Marcador | Sinal de alteração |
|---|---|
| Velocidade | < 3 sílabas/s |
| Pausas | média > 0,6 s |
| Jitter | > 2 % |
| Shimmer | > 15 % |
| HNR | < 7 dB |
| Variação de intensidade | > 8 dB |

## Do simulador para hardware quântico real

O circuito usa só RY e CRY, por isso vai direto para o Qiskit:

```python
from qiskit import QuantumCircuit
qc = QuantumCircuit(5, 1)
for q, x in enumerate(marcadores):            # marcadores em [0,1]
    qc.ry(np.pi * x, q)
for q, w in enumerate([0.35, 0.25, 0.25, 0.15]):
    qc.cry(np.pi * w, q, 4)
qc.measure(4, 0)
```

---
© Pedro Paulo Ribeiro · [inforpop.com](https://www.inforpop.com)
