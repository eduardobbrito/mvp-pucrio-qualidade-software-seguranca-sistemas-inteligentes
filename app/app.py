"""
API + front-end do MVP de recomendação de tamanho Zee.Dog.

Rotas
  GET  /              -> interface web
  GET  /api/racas     -> raças com medidas médias (e faixas) para autopreencher o formulário
  GET  /api/produtos  -> produtos, tamanhos e faixas de regulagem
  POST /api/predict   -> recomenda o tamanho (modelo de ML) e confere com a regra de negócio
  GET  /api/health    -> status do serviço e do modelo

Execução:  python app/app.py   (ou  flask --app app/app.py run)
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from referencia_zeedog import tamanho_no_site  # noqa: E402
from regras_zeedog import (  # noqa: E402
    FOLGA_CM,
    LIMITES_MEDIDAS,
    PRODUTOS,
    TAMANHOS_VALIDOS_POR_PRODUTO,
    descrever_tamanho,
    recomendar_por_regra,
)

MODELO_PATH = Path(os.environ.get("ZEEDOG_MODELO", BASE / "modelo" / "modelo_zeedog.pkl"))
HASH_PATH = MODELO_PATH.with_suffix(".sha256")
RACAS_PATH = BASE / "data" / "racas_tarigs.csv"
FEATURES = ["tipo_produto", "peso_kg", "altura_cm", "pescoco_cm", "comprimento_cm", "torax_cm"]

log = logging.getLogger("zeedog")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class EntradaInvalidaError(ValueError):
    def __init__(self, erros: list[str]):
        super().__init__("; ".join(erros))
        self.erros = erros


# ---------------------------------------------------------------------------
# Carga embarcada do modelo (com verificação de integridade do pickle)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def carregar_modelo():
    if not MODELO_PATH.exists():
        raise FileNotFoundError(f"Modelo não encontrado em {MODELO_PATH}")
    if HASH_PATH.exists():
        esperado = HASH_PATH.read_text().strip().split()[0]
        atual = hashlib.sha256(MODELO_PATH.read_bytes()).hexdigest()
        if atual != esperado:
            # Lembrete: pickle pode executar código, então nunca carrego um arquivo adulterado.
            raise RuntimeError("Falha de integridade: SHA-256 do modelo não confere.")
    return joblib.load(MODELO_PATH)


@lru_cache(maxsize=1)
def carregar_racas() -> list[dict]:
    df = pd.read_csv(RACAS_PATH)
    cols = {
        "peso": "peso_kg",
        "altura": "altura_cm",
        "pescoco": "pescoco_cm",
        "comprimento": "comprimento_cm",
        "torax": "torax_cm",
    }
    racas = []
    for _, r in df.sort_values("raca_pt").iterrows():
        racas.append(
            {
                "raca": r.raca,
                "raca_pt": r.raca_pt,
                "medias": {v: float(r[f"{k}_medio"]) for k, v in cols.items()},
                "faixas": {v: [float(r[f"{k}_min"]), float(r[f"{k}_max"])] for k, v in cols.items()},
            }
        )
    return racas


# ---------------------------------------------------------------------------
# Validação de entrada (allow-list, tipos, faixas)
# ---------------------------------------------------------------------------
def validar_payload(payload) -> dict:
    if not isinstance(payload, dict):
        raise EntradaInvalidaError(["O corpo da requisição deve ser um objeto JSON."])
    erros = []
    extras = set(payload) - set(FEATURES) - {"raca"}
    if extras:
        erros.append(f"Campos não permitidos: {', '.join(sorted(map(str, extras)))[:200]}")
    tipo = payload.get("tipo_produto")
    if not isinstance(tipo, str) or tipo not in PRODUTOS:
        erros.append("tipo_produto inválido. Valores aceitos: " + ", ".join(PRODUTOS))
    limpo = {"tipo_produto": tipo}
    for campo, (lo, hi) in LIMITES_MEDIDAS.items():
        v = payload.get(campo)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            erros.append(f"{campo} é obrigatório e deve ser numérico.")
            continue
        if not lo <= v <= hi:
            erros.append(f"{campo} deve estar entre {lo:g} e {hi:g}.")
            continue
        limpo[campo] = float(v)
    # "raca" é opcional e só serve para buscar a referência do site; precisa ser uma raça conhecida
    raca = payload.get("raca")
    if raca is not None:
        if not isinstance(raca, str) or raca not in racas_validas():
            erros.append("raca inválida.")
        else:
            limpo["raca"] = raca
    if erros:
        raise EntradaInvalidaError(erros)
    return limpo


def racas_validas() -> set[str]:
    return {r["raca"] for r in carregar_racas()}


def prever(dados: dict) -> dict:
    """Predição do modelo restrita aos tamanhos que existem no produto."""
    modelo = carregar_modelo()
    entrada = pd.DataFrame([{k: dados[k] for k in FEATURES}])
    proba = modelo.predict_proba(entrada)[0]
    validos = TAMANHOS_VALIDOS_POR_PRODUTO[dados["tipo_produto"]]
    probs = {c: float(p) for c, p in zip(modelo.classes_, proba) if c in validos}
    total = sum(probs.values())
    if total <= 0:  # improvável; cai para a regra de negócio
        return {"tamanho": None, "confianca": 0.0, "probabilidades": {}}
    probs = {c: p / total for c, p in probs.items()}
    tamanho = max(probs, key=probs.get)
    return {
        "tamanho": tamanho,
        "confianca": round(probs[tamanho], 4),
        "probabilidades": {c: round(probs.get(c, 0.0), 4) for c in validos},
    }


# ---------------------------------------------------------------------------
# App Flask
# ---------------------------------------------------------------------------
def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024  # payload pequeno: evita abuso
    app.json.sort_keys = False  # mantém a ordem PP, P, M, G nas respostas

    @app.after_request
    def cabecalhos_seguranca(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com; img-src 'self' data:; frame-ancestors 'none'"
        )
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        try:
            carregar_modelo()
            return jsonify(status="ok", modelo=MODELO_PATH.name)
        except Exception:  # noqa: BLE001
            log.exception("Modelo indisponível")
            return jsonify(status="erro", mensagem="Modelo indisponível"), 503

    @app.get("/api/racas")
    def racas():
        return jsonify(carregar_racas())

    @app.get("/api/produtos")
    def produtos():
        out = []
        for chave, p in PRODUTOS.items():
            out.append(
                {
                    "id": chave,
                    "nome": p["nome"],
                    "tamanhos": {t: descrever_tamanho(chave, t) for t in p["tamanhos"]},
                    "comprimento_peca": p.get("comprimento_peca"),
                }
            )
        return jsonify(produtos=out, folga_cm=FOLGA_CM)

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        try:
            dados = validar_payload(payload)
        except EntradaInvalidaError as e:
            return jsonify(erro="Dados inválidos", detalhes=e.erros), 400
        try:
            ml = prever(dados)
        except Exception:  # noqa: BLE001
            log.exception("Falha na predição")  # não registra as medidas do usuário
            return jsonify(erro="Serviço de predição indisponível"), 503

        regra = recomendar_por_regra(dados["tipo_produto"], dados)
        tamanho = ml["tamanho"] or regra["tamanho"]
        site = tamanho_no_site(dados["raca"], dados["tipo_produto"]) if "raca" in dados else None
        return jsonify(
            {
                "produto": PRODUTOS[dados["tipo_produto"]]["nome"],
                "tipo_produto": dados["tipo_produto"],
                "tamanho_recomendado": tamanho,
                "confianca": ml["confianca"],
                "probabilidades": ml["probabilidades"],
                "folga_cm": FOLGA_CM,
                "faixas_do_tamanho": descrever_tamanho(dados["tipo_produto"], tamanho),
                "regra_negocio": {
                    "tamanho": regra["tamanho"],
                    "encaixe": regra["encaixe"],
                    "concorda_com_modelo": regra["tamanho"] == tamanho,
                },
                # Tamanho que a tabela por raça do zeedog.com.br indica (None se não houver referência)
                "referencia_site_zeedog": None
                if site is None
                else {"tamanho": site, "concorda_com_app": site == tamanho},
            }
        )

    @app.errorhandler(404)
    def nao_encontrado(_):
        return jsonify(erro="Recurso não encontrado"), 404

    @app.errorhandler(405)
    def metodo(_):
        return jsonify(erro="Método não permitido"), 405

    @app.errorhandler(413)
    def grande(_):
        return jsonify(erro="Requisição muito grande"), 413

    @app.errorhandler(500)
    def interno(_):
        return jsonify(erro="Erro interno"), 500

    return app


app = create_app()

if __name__ == "__main__":
    # Deixo o debug desligado por padrão (o debugger do Werkzeug permite execução remota de código)
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
