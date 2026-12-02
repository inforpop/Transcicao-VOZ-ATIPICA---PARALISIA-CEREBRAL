"""
app.py - Descrição e reconhecimento de fala com paralisia cerebral
Dashboard Flask: Computação Clássica, Computação Quântica e Treino da voz.
Tudo offline: sem Google ou outros serviços de terceiros.

Autor: Pedro Paulo Ribeiro - www.inforpop.com
"""
import os
import re
import tempfile
import uuid

import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from flask.json.provider import DefaultJSONProvider
from werkzeug.utils import secure_filename

from analise_classica import SR, analisar, carregar_audio, descrever
from analise_quantica import analisar_quantico
from reconhecedor import ModeloVoz
from inteligibilidade import comparar

BASE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(BASE, "amostras", "demo_fala_pc.wav")
EXT = {".wav", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".flac", ".aac", ".mp4"}
MODELO = ModeloVoz(os.environ.get("MODELO_VOZ_DIR", os.path.join(BASE, "modelo_voz")))


class JSONNumpy(DefaultJSONProvider):
    """Converte tipos NumPy (int64, float64, bool_) para JSON."""
    @staticmethod
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return DefaultJSONProvider.default(o)


app = Flask(__name__)
app.json = JSONNumpy(app)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024   # 25 MB


def virgula(textos):
    """Usa vírgula decimal (padrão brasileiro) nos textos descritivos."""
    return [re.sub(r"(\d)\.(\d)", r"\1,\2", t) for t in textos]


def ler_upload(campo="audio"):
    """Salva o arquivo enviado e devolve o sinal (16 kHz, mono)."""
    arq = request.files.get(campo)
    if not arq or not arq.filename:
        raise ValueError("Envie um arquivo de áudio.")
    ext = os.path.splitext(arq.filename)[1].lower()
    if ext not in EXT:
        raise ValueError(f"Formato {ext} não suportado.")
    tmp = os.path.join(tempfile.gettempdir(), uuid.uuid4().hex + secure_filename(arq.filename))
    arq.save(tmp)
    try:
        return carregar_audio(tmp), arq.filename
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def processar(x, opcoes=None):
    opcoes = opcoes or {}
    if len(x) < SR * 0.5:
        raise ValueError("Áudio muito curto (mínimo 0,5 s).")
    x = x[: SR * 180]                                   # analisa até 3 minutos
    a = analisar(x)
    if a["tempo_fala"] == 0:
        raise ValueError(virgula(descrever(a)[0])[0])
    texto, sinais, perfil = descrever(a)
    a["descricao"] = virgula(texto)
    a["sinais"] = sinais
    a["perfil"] = perfil

    # reconhecedor próprio (treinado com a voz do usuário)
    rec = None
    if opcoes.get("reconhecer", True) and MODELO.feats:
        if opcoes.get("por_trecho"):
            itens = MODELO.reconhecer_trechos(x, a["segmentos"])
            rec = {"modo": "trechos", "itens": itens,
                   "frase_classica": " · ".join(i["classico"]["frase"] if not i["classico"]["fora_do_vocabulario"] else "?" for i in itens),
                   "frase_quantica": " · ".join(i["quantico"]["frase"] for i in itens)}
        else:
            rec = MODELO.reconhecer(x)
            rec["modo"] = "frase"

    # conferência: o que foi dito x o que o reconhecedor entendeu
    esperado = opcoes.get("esperado", "").strip()
    conferencia = None
    if esperado and rec:
        obtido = (" ".join(i["classico"]["frase"] for i in rec["itens"] if not i["classico"]["fora_do_vocabulario"])
                  if rec["modo"] == "trechos" else rec["classico"]["frase"])
        conferencia = comparar(esperado, obtido)
        conferencia["obtido"] = obtido
    q = analisar_quantico(a)
    q["texto"] = virgula(q["texto"])
    return {"classica": a, "quantica": q, "reconhecimento": rec, "conferencia": conferencia}


# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analisar", methods=["POST"])
def rota_analisar():
    try:
        x, nome = ler_upload()
        f = request.form
        r = processar(x, {
            "esperado": f.get("esperado", "")[:1000],
            "reconhecer": f.get("reconhecer", "1") == "1", "por_trecho": f.get("por_trecho") == "1"})
        r["arquivo"] = nome
        return jsonify(r)
    except Exception as e:
        return jsonify(erro=str(e)), 422


@app.route("/demo")
def rota_demo():
    if not os.path.exists(DEMO):
        from gerar_demo import gerar
        gerar(DEMO)
    r = processar(carregar_audio(DEMO), {"reconhecer": False})
    r["arquivo"] = "demo_fala_pc.wav (áudio sintético)"
    return jsonify(r)


@app.route("/comparar", methods=["POST"])
def rota_comparar():
    d = request.get_json(force=True)
    return jsonify(comparar(d.get("esperado", ""), d.get("obtido", "")))


# ---------------- treino do reconhecedor próprio ----------------
@app.route("/modelo")
def rota_modelo():
    return jsonify(MODELO.resumo_vocab())


@app.route("/treinar", methods=["POST"])
def rota_treinar():
    try:
        x, _ = ler_upload()
        dur = MODELO.adicionar(request.form.get("rotulo", ""), x)
        r = MODELO.resumo_vocab()
        r["duracao"] = dur
        return jsonify(r)
    except Exception as e:
        return jsonify(erro=str(e)), 422


@app.route("/modelo/remover", methods=["POST"])
def rota_remover():
    d = request.get_json(force=True)
    MODELO.remover(d.get("rotulo", ""), d.get("indice"))
    return jsonify(MODELO.resumo_vocab())


@app.route("/modelo/avaliar")
def rota_avaliar():
    return jsonify(MODELO.avaliar())


@app.route("/modelo/exportar")
def rota_exportar():
    return Response(MODELO.bytes_npz(), mimetype="application/octet-stream",
                    headers={"Content-Disposition": "attachment; filename=modelo_voz.npz"})


@app.route("/modelo/importar", methods=["POST"])
def rota_importar():
    arq = request.files.get("modelo")
    if not arq:
        return jsonify(erro="Envie o arquivo modelo_voz.npz."), 400
    try:
        MODELO.importar(arq.read())
        return jsonify(MODELO.resumo_vocab())
    except Exception as e:
        return jsonify(erro=f"Não foi possível importar: {e}."), 422


@app.route("/saude")
def saude():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
