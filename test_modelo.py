"""
Testes automatizados do MVP Zee.Dog (pytest -v).

Escrevi estes testes para impedir que um modelo que não atenda aos requisitos de desempenho seja
implantado. Se alguém substituir modelo/modelo_zeedog.pkl por um modelo pior,
os testes de threshold falham e o deploy deve ser bloqueado.

Requisitos de desempenho (que eu defini, medidos no golden dataset):
  * Acurácia  >= 0.85
  * F1-Macro  >= 0.80
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from app.app import FEATURES, create_app
from regras_zeedog import TAMANHOS_VALIDOS_POR_PRODUTO, recomendar_por_regra

BASE = Path(__file__).resolve().parent
MODELO = BASE / "modelo" / "modelo_zeedog.pkl"
HASH = BASE / "modelo" / "modelo_zeedog.sha256"
GOLDEN = BASE / "modelo" / "golden_dataset.csv"

LIMIAR_ACURACIA = 0.85
LIMIAR_F1_MACRO = 0.80

CAO_PEQUENO = {
    "peso_kg": 2.0,
    "altura_cm": 19.0,
    "pescoco_cm": 25.0,
    "comprimento_cm": 24.0,
    "torax_cm": 30.0,
}  # porte de Chihuahua
CAO_GRANDE = {
    "peso_kg": 35.0,
    "altura_cm": 60.0,
    "pescoco_cm": 52.0,
    "comprimento_cm": 62.0,
    "torax_cm": 92.0,
}  # Labrador/Golden


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def modelo():
    return joblib.load(MODELO)


@pytest.fixture(scope="session")
def golden():
    return pd.read_csv(GOLDEN, dtype={"tamanho_esperado": str})


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def prever(modelo, tipo_produto, medidas):
    return str(modelo.predict(pd.DataFrame([{"tipo_produto": tipo_produto, **medidas}])[FEATURES])[0])


# ------------------------------------------------- 1. artefatos existem
def test_modelo_exportado_existe():
    assert MODELO.is_file() and MODELO.stat().st_size > 0


def test_golden_dataset_existe_e_tem_colunas():
    assert GOLDEN.is_file()
    df = pd.read_csv(GOLDEN)
    assert set(FEATURES + ["tamanho_esperado"]) <= set(df.columns)
    assert len(df) >= 500, "golden dataset pequeno demais para medir desempenho"


def test_integridade_sha256_do_modelo():
    esperado = HASH.read_text().split()[0]
    assert hashlib.sha256(MODELO.read_bytes()).hexdigest() == esperado


def test_modelo_e_pipeline_com_probabilidades(modelo):
    assert hasattr(modelo, "predict_proba"), "a API exibe a confiança: o modelo precisa de predict_proba"


# ------------------------------------------------- 2. thresholds de desempenho
def test_acuracia_minima(modelo, golden):
    pred = modelo.predict(golden[FEATURES]).astype(str)
    acc = accuracy_score(golden["tamanho_esperado"], pred)
    assert acc >= LIMIAR_ACURACIA, f"Acurácia {acc:.3f} abaixo do mínimo {LIMIAR_ACURACIA}"


def test_f1_macro_minimo(modelo, golden):
    pred = modelo.predict(golden[FEATURES]).astype(str)
    f1 = f1_score(golden["tamanho_esperado"], pred, average="macro")
    assert f1 >= LIMIAR_F1_MACRO, f"F1-Macro {f1:.3f} abaixo do mínimo {LIMIAR_F1_MACRO}"


@pytest.mark.parametrize("produto", list(TAMANHOS_VALIDOS_POR_PRODUTO))
def test_acuracia_minima_por_produto(modelo, golden, produto):
    """Nenhum produto pode ficar muito abaixo da média (evita um modelo bom 'na média' e ruim num produto)."""
    sub = golden[golden.tipo_produto == produto]
    acc = accuracy_score(sub["tamanho_esperado"], modelo.predict(sub[FEATURES]).astype(str))
    assert acc >= 0.80, f"{produto}: acurácia {acc:.3f} < 0.80"


# ------------------------------------------------- 3. cenários ponta a ponta
@pytest.mark.parametrize(
    "produto,esperado",
    [
        ("coleira", "PP"),
        ("peitoral_h", "PP"),
        ("peitoral_flyharness", "1"),
        ("casaco", "PP"),
    ],
)
def test_cao_porte_pequeno(modelo, produto, esperado):
    assert recomendar_por_regra(produto, CAO_PEQUENO)["tamanho"] == esperado  # regra de negócio
    assert prever(modelo, produto, CAO_PEQUENO) == esperado  # modelo de ML


@pytest.mark.parametrize(
    "produto,esperado",
    [
        ("coleira", "G"),
        ("peitoral_h", "G"),
        ("peitoral_flyharness", "5"),
        ("casaco", "GG"),
    ],
)
def test_cao_porte_grande(modelo, produto, esperado):
    assert recomendar_por_regra(produto, CAO_GRANDE)["tamanho"] == esperado
    assert prever(modelo, produto, CAO_GRANDE) == esperado


def test_folga_de_2cm_e_aplicada():
    # pescoço 31 cm + 2 = 33 -> ainda cabe no PP da coleira (22–33), mas o P (31–43) é mais confortável
    assert recomendar_por_regra("coleira", {"pescoco_cm": 31.0})["tamanho"] == "P"
    # pescoço 20 cm + 2 = 22 -> só o PP acomoda
    assert recomendar_por_regra("coleira", {"pescoco_cm": 20.0})["tamanho"] == "PP"


def test_api_predict_ponta_a_ponta(client):
    resp = client.post("/api/predict", json={"tipo_produto": "peitoral_h", **CAO_GRANDE})
    assert resp.status_code == 200
    corpo = resp.get_json()
    assert corpo["tamanho_recomendado"] == "G"
    assert 0.0 <= corpo["confianca"] <= 1.0
    assert set(corpo["probabilidades"]) == set(TAMANHOS_VALIDOS_POR_PRODUTO["peitoral_h"])
    assert corpo["regra_negocio"]["tamanho"] == "G"


def test_api_nunca_sugere_tamanho_inexistente(client):
    # um cão gigante não pode receber "GG" numa coleira (que vai só até G)
    resp = client.post("/api/predict", json={"tipo_produto": "coleira", **CAO_GRANDE, "pescoco_cm": 75.0})
    assert resp.get_json()["tamanho_recomendado"] in TAMANHOS_VALIDOS_POR_PRODUTO["coleira"]


def test_api_lista_racas(client):
    resp = client.get("/api/racas")
    assert resp.status_code == 200
    racas = resp.get_json()
    assert len(racas) >= 60
    assert {"raca", "raca_pt", "medias", "faixas"} <= set(racas[0])
    assert set(racas[0]["medias"]) == set(FEATURES) - {"tipo_produto"}


def test_api_mostra_referencia_do_site_zeedog(client):
    medias = [r for r in client.get("/api/racas").get_json() if r["raca"] == "Beagle"][0]["medias"]
    corpo = client.post("/api/predict", json={"tipo_produto": "coleira", "raca": "Beagle", **medias}).get_json()
    ref = corpo["referencia_site_zeedog"]
    assert ref is not None and ref["tamanho"] in TAMANHOS_VALIDOS_POR_PRODUTO["coleira"]
    assert ref["concorda_com_app"] == (ref["tamanho"] == corpo["tamanho_recomendado"])
    # Peitoral H não tem correspondente no breedSizes do site
    corpo_h = client.post("/api/predict", json={"tipo_produto": "peitoral_h", "raca": "Beagle", **medias}).get_json()
    assert corpo_h["referencia_site_zeedog"] is None


# ------------------------------------------------- 4. segurança da API
@pytest.mark.parametrize(
    "payload",
    [
        {"tipo_produto": "coleira'; DROP TABLE pedidos;--", **CAO_PEQUENO},
        {"tipo_produto": "<script>alert(1)</script>", **CAO_PEQUENO},
        {"tipo_produto": "coleira", **CAO_PEQUENO, "pescoco_cm": "27; rm -rf /"},
        {"tipo_produto": "coleira", **CAO_PEQUENO, "torax_cm": -10},
        {"tipo_produto": "coleira", **CAO_PEQUENO, "peso_kg": 9999},
        {"tipo_produto": "coleira", **CAO_PEQUENO, "peso_kg": True},
        {"tipo_produto": "coleira", **CAO_PEQUENO, "is_admin": True},
        {"tipo_produto": "coleira", **CAO_PEQUENO, "raca": "<img src=x onerror=alert(1)>"},
        {"tipo_produto": "coleira"},
        [1, 2, 3],
    ],
)
def test_api_rejeita_entradas_invalidas(client, payload):
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 400
    assert "erro" in resp.get_json()


def test_api_rejeita_nan_e_infinito(client):
    corpo = (
        '{"tipo_produto": "coleira", "peso_kg": NaN, "altura_cm": 20, '
        '"pescoco_cm": Infinity, "comprimento_cm": 25, "torax_cm": 33}'
    )
    resp = client.post("/api/predict", data=corpo, content_type="application/json")
    assert resp.status_code == 400


def test_api_rejeita_payload_grande(client):
    resp = client.post("/api/predict", data="x" * 10_000, content_type="application/json")
    assert resp.status_code == 413


def test_cabecalhos_de_seguranca(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in resp.headers["Content-Security-Policy"]
