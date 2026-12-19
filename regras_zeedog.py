"""
Regras de negócio da recomendação de tamanho Zee.Dog.

Deixei este módulo como a ÚNICA fonte da verdade das tabelas de medidas dos 8 produtos e
da regra de folga/desempate. Uso este módulo em:
  * gerar_dataset.py  -> para rotular o dataset de treino;
  * app/app.py        -> para validar entradas e conferir a predição do modelo;
  * test_modelo.py    -> para gerar cenários de teste ponta a ponta.

Regra de negócio (enunciado do projeto):
  1. Somar SEMPRE +2 cm de folga de conforto às medidas corporais do cão.
  2. Quando houver sobreposição entre tamanhos, escolher o tamanho que acomode
     TODAS as medidas exigidas pelo produto com conforto.

Como operacionalizei a regra 2 (decisões que documentei no README):
  * Um tamanho é "compatível" quando todas as medidas exigidas (+2 cm) estão
    dentro das faixas de regulagem daquele tamanho.
  * Entre os compatíveis, escolho o de MAIOR CONFORTO, definido como a maior
    margem relativa mínima até a borda da regulagem (a medida fica mais perto
    do centro da faixa, sobrando ajuste para apertar e para afrouxar).
    Empate -> o tamanho maior.
  * Se nenhum tamanho acomoda todas as medidas, escolho o que tem a menor
    soma de centímetros fora das faixas (empate -> o maior) e marco o
    encaixe como "aproximado".
"""

from __future__ import annotations

from dataclasses import dataclass

FOLGA_CM = 2.0

# Medidas corporais aceitas (nome da coluna -> descrição)
MEDIDAS = {
    "peso_kg": "Peso (kg)",
    "altura_cm": "Altura na cernelha (cm)",
    "pescoco_cm": "Circunferência do pescoço (cm)",
    "comprimento_cm": "Comprimento das costas (cm)",
    "torax_cm": "Circunferência do tórax (cm)",
}

# Limites de sanidade que uso na validação de entrada (API e notebook).
LIMITES_MEDIDAS = {
    "peso_kg": (0.5, 120.0),
    "altura_cm": (10.0, 110.0),
    "pescoco_cm": (10.0, 100.0),
    "comprimento_cm": (10.0, 120.0),
    "torax_cm": (15.0, 150.0),
}

# Pescoço "fixo" do Peitoral Airmesh: assumi que a peça acomoda pescoços de
# até o valor fixo e no máximo 8 cm menores (premissa documentada).
TOLERANCIA_PESCOCO_FIXO = 8.0


@dataclass(frozen=True)
class Restricao:
    medida: str  # coluna corporal usada (pescoco_cm, torax_cm ...)
    rotulo: str  # nome da medida na tabela da Zee.Dog
    minimo: float
    maximo: float


# ---------------------------------------------------------------------------
# Tabelas oficiais (cm). "frente" dos produtos é comparada com o pescoço do cão
# (premissa que assumi: a regulagem da frente envolve a base do pescoço/peito).
# ---------------------------------------------------------------------------
def _r(medida, rotulo, a, b):
    return Restricao(medida, rotulo, float(a), float(b))


def _fixo(medida, rotulo, valor):
    return Restricao(medida, rotulo, float(valor) - TOLERANCIA_PESCOCO_FIXO, float(valor))


PRODUTOS: dict[str, dict] = {
    "casaco": {
        "nome": "Casaco",
        "tamanhos": {
            "PP": [_r("pescoco_cm", "Regulagem da frente", 28, 37), _r("torax_cm", "Tórax", 34, 46)],
            "P": [_r("pescoco_cm", "Regulagem da frente", 38, 46), _r("torax_cm", "Tórax", 42, 56)],
            "M": [_r("pescoco_cm", "Regulagem da frente", 45, 53), _r("torax_cm", "Tórax", 52, 70)],
            "G": [_r("pescoco_cm", "Regulagem da frente", 50, 60), _r("torax_cm", "Tórax", 60, 78)],
            "GG": [_r("pescoco_cm", "Regulagem da frente", 60, 72), _r("torax_cm", "Tórax", 72, 90)],
        },
        # Comprimento da peça: é a medida da roupa, não uma faixa de regulagem.
        # Mostro ao usuário como informação, mas não uso na regra de encaixe.
        "comprimento_peca": {"PP": 27, "P": 32, "M": 40, "G": 46, "GG": 52},
    },
    "coleira": {
        "nome": "Coleira",
        "tamanhos": {
            "PP": [_r("pescoco_cm", "Regulagem do pescoço", 22, 33)],
            "P": [_r("pescoco_cm", "Regulagem do pescoço", 31, 43)],
            "M": [_r("pescoco_cm", "Regulagem do pescoço", 37, 53)],
            "G": [_r("pescoco_cm", "Regulagem do pescoço", 45, 70)],
        },
        "largura_tira": {"PP": 1, "P": 1.5, "M": 2, "G": 2.5},
    },
    "peitoral_airmesh": {
        "nome": "Peitoral Airmesh",
        "tamanhos": {
            "PP": [_fixo("pescoco_cm", "Pescoço fixo", 24), _r("torax_cm", "Regulagem da cintura/tórax", 29, 41)],
            "P": [_fixo("pescoco_cm", "Pescoço fixo", 32), _r("torax_cm", "Regulagem da cintura/tórax", 33.5, 50)],
            "M": [_fixo("pescoco_cm", "Pescoço fixo", 40), _r("torax_cm", "Regulagem da cintura/tórax", 40, 59)],
            "G": [_fixo("pescoco_cm", "Pescoço fixo", 48), _r("torax_cm", "Regulagem da cintura/tórax", 67, 102)],
        },
    },
    "peitoral_airmesh_ajustavel": {
        "nome": "Peitoral Airmesh Ajustável",
        "tamanhos": {
            "PP": [_r("pescoco_cm", "Regulagem do pescoço", 19, 24), _r("torax_cm", "Regulagem do tórax", 33, 41)],
            "P": [_r("pescoco_cm", "Regulagem do pescoço", 27, 32), _r("torax_cm", "Regulagem do tórax", 41, 51)],
            "M": [_r("pescoco_cm", "Regulagem do pescoço", 35, 40), _r("torax_cm", "Regulagem do tórax", 52, 62)],
            "G": [_r("pescoco_cm", "Regulagem do pescoço", 43, 48), _r("torax_cm", "Regulagem do tórax", 63, 82)],
        },
    },
    "peitoral_antipuxao": {
        "nome": "Peitoral Antipuxão",
        "tamanhos": {
            "P": [
                _r("torax_cm", "Regulagem do tórax", 50, 77.5),
                _r("pescoco_cm", "Regulagem do peito/frente", 31, 38.5),
            ],
            "M": [
                _r("torax_cm", "Regulagem do tórax", 62.5, 98),
                _r("pescoco_cm", "Regulagem do peito/frente", 33.5, 40),
            ],
            "G": [
                _r("torax_cm", "Regulagem do tórax", 66.5, 105),
                _r("pescoco_cm", "Regulagem do peito/frente", 36, 47),
            ],
        },
        "largura_tira": {"P": 1.5, "M": 2, "G": 2.5},
    },
    "peitoral_softerwalk": {
        "nome": "Peitoral Antipuxão Softerwalk",
        "tamanhos": {
            "P": [_r("pescoco_cm", "Regulagem da frente", 24, 26), _r("torax_cm", "Regulagem do tórax", 41, 54)],
            "M": [_r("pescoco_cm", "Regulagem da frente", 33, 40), _r("torax_cm", "Regulagem do tórax", 61, 80)],
            "G": [_r("pescoco_cm", "Regulagem da frente", 42, 50), _r("torax_cm", "Regulagem do tórax", 78, 106)],
        },
    },
    "peitoral_flyharness": {
        "nome": "Peitoral Flyharness",
        "tamanhos": {
            "1": [_r("torax_cm", "Regulagem do tórax", 34, 45)],
            "2": [_r("torax_cm", "Regulagem do tórax", 43, 65)],
            "3": [_r("torax_cm", "Regulagem do tórax", 55, 77)],
            "4": [_r("torax_cm", "Regulagem do tórax", 62, 86)],
            "5": [_r("torax_cm", "Regulagem do tórax", 73, 103)],
        },
    },
    "peitoral_h": {
        "nome": "Peitoral H",
        "tamanhos": {
            "PP": [_r("pescoco_cm", "Regulagem do pescoço", 20, 34), _r("torax_cm", "Regulagem do tórax", 23, 38)],
            "P": [_r("pescoco_cm", "Regulagem do pescoço", 24, 38), _r("torax_cm", "Regulagem do tórax", 32, 53)],
            "M": [_r("pescoco_cm", "Regulagem do pescoço", 31, 50), _r("torax_cm", "Regulagem do tórax", 42, 69)],
            "G": [_r("pescoco_cm", "Regulagem do pescoço", 40, 67), _r("torax_cm", "Regulagem do tórax", 62, 107)],
        },
        "largura_tira": {"PP": 1, "P": 1.5, "M": 2, "G": 2.5},
    },
}

TIPOS_PRODUTO = list(PRODUTOS.keys())
ORDEM_TAMANHOS = ["PP", "P", "M", "G", "GG", "1", "2", "3", "4", "5"]
TAMANHOS_VALIDOS_POR_PRODUTO = {k: list(v["tamanhos"].keys()) for k, v in PRODUTOS.items()}


def tamanhos_validos(tipo_produto: str) -> list[str]:
    return list(PRODUTOS[tipo_produto]["tamanhos"].keys())


def _conforto(valor: float, r: Restricao) -> float:
    """Margem relativa até a borda mais próxima (0 = na borda, 0.5 = no centro)."""
    largura = max(r.maximo - r.minimo, 1e-9)
    return min(valor - r.minimo, r.maximo - valor) / largura


def _violacao(valor: float, r: Restricao) -> float:
    if valor < r.minimo:
        return r.minimo - valor
    if valor > r.maximo:
        return valor - r.maximo
    return 0.0


def recomendar_por_regra(tipo_produto: str, medidas: dict, folga: float = FOLGA_CM) -> dict:
    """Aplica a regra de negócio e devolve tamanho, tipo de encaixe e detalhes.

    `medidas` deve conter as medidas corporais REAIS do cão (sem folga);
    eu somo a folga aqui.
    """
    if tipo_produto not in PRODUTOS:
        raise ValueError(f"tipo_produto inválido: {tipo_produto!r}")
    produto = PRODUTOS[tipo_produto]
    tamanhos = produto["tamanhos"]
    ordem = list(tamanhos.keys())

    avaliacao = []
    for idx, (tam, restricoes) in enumerate(tamanhos.items()):
        valores = [float(medidas[r.medida]) + folga for r in restricoes]
        viol = sum(_violacao(v, r) for v, r in zip(valores, restricoes))
        conf = min(_conforto(v, r) for v, r in zip(valores, restricoes))
        avaliacao.append({"tamanho": tam, "idx": idx, "violacao": viol, "conforto": conf})

    compativeis = [a for a in avaliacao if a["violacao"] == 0]
    if compativeis:
        escolhido = max(compativeis, key=lambda a: (round(a["conforto"], 6), a["idx"]))
        encaixe = "ideal"
    else:
        escolhido = min(avaliacao, key=lambda a: (round(a["violacao"], 6), -a["idx"]))
        encaixe = "aproximado"

    return {
        "tamanho": escolhido["tamanho"],
        "encaixe": encaixe,
        "tamanhos_compativeis": [a["tamanho"] for a in compativeis],
        "ordem": ordem,
    }


def descrever_tamanho(tipo_produto: str, tamanho: str) -> list[dict]:
    """Faixas do tamanho, para exibir ao usuário no front-end."""
    out = []
    for r in PRODUTOS[tipo_produto]["tamanhos"][tamanho]:
        out.append({"medida": r.rotulo, "min": r.minimo, "max": r.maximo})
    return out
