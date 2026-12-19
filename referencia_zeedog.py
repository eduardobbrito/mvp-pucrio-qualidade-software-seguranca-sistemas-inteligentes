"""
Referência externa: tamanhos recomendados hoje pelo site zeedog.com.br por raça
(arquivo data/raw/breedSizes_zeedog.json).

Uso este módulo no app (para exibir "o site indica X" ao lado da recomendação do modelo)
e na análise em analises/comparar_breedsizes.py.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ARQUIVO = Path(__file__).resolve().parent / "data" / "raw" / "breedSizes_zeedog.json"

# chave en_name do breedSizes -> raça da TARIGS
MAPA_RACAS = {
    "american staffordshire terrier": "American Staffordshire Terrier",
    "australian shepherd": "Australian Shepherd",
    "basset hound": "Basset Hound",
    "beagle": "Beagle",
    "bearded collie": "Bearded Collie",
    "bernese mountain dog": "Bernese Mountain Dog",
    "border collie": "Border Collie",
    "boxer": "Boxer",
    "bull terrier": "Bull Terrier",
    "cairn terrier": "Cairn Terrier",
    "chihuahua": "Chihuahua",
    "chow chow": "Chow Chow",
    "cocker spaniel": "Cocker Spaniel",
    "collie": "Collie",
    "dachshund": "Dachshund",
    "teckel": "Dachshund",
    "dalmatian": "Dalmatian",
    "dobermann": "Doberman",
    "fox terrier": "Fox Terrier",
    "french bulldog": "French Bulldog",
    "german shepherd": "German Shepherd",
    "german spitz": "Miniature Spitz",
    "golden retriever": "Golden Retriever",
    "great dane": "Great Dane",
    # Deixei o "greyhound" de fora: no site ele recebe coleira PP, ou seja, é o Galgo Italiano,
    # não o Greyhound da TARIGS (pescoço ~50 cm)
    "irish red setter": "Irish Red Setter",
    "jack russell": "Jack Russell Terrier",
    "labrador retriever": "Labrador Retriever",
    "lhasa apso": "Lhasa Apso",
    "maltese": "Maltese",
    "newfoundland": "Newfoundland",
    "old english sheepdog": "Old English Sheepdog",
    "pequinese": "Pekingese",
    "pinscher": "Miniature Pinscher",
    "pomeranian": "Pomeranian",
    "poodle": "Miniature and Medium Poodle",
    "pug": "Pug",
    "rhodesian ridgeback": "Rhodesian Ridgeback",
    "rottweiler": "Rottweiler",
    "saint bernard": "Saint Bernard",
    "schnauzer": "Miniature Schnauzer",
    "scottish terrier": "Scottish Terrier",
    "shetland shepherd": "Shetland Sheepdog",
    "shih tzu": "Shih Tzu",
    "siberian husky": "Siberian Husky",
    "staffordshire bull terrier": "Staffordshire Bull Terrier",
    "west highland terrier": "West Highland White Terrier",
    "whippet": "Whippet",
    "yorkshire": "Yorkshire Terrier",
    "bichon havanese": "Havanese",
}

# chave de produto do breedSizes -> produto do app (stepin e sweater não correspondem
# ao Peitoral H nem ao Casaco, então deixei esses dois produtos sem referência)
MAPA_PRODUTOS = {
    "collar": ("coleira", "certo"),
    "air_mesh": ("peitoral_airmesh", "certo"),
    "soft_walk": ("peitoral_softerwalk", "certo"),
    "fly_harness": ("peitoral_flyharness", "certo"),
    "meshplus": ("peitoral_airmesh_ajustavel", "provável"),
    "obedience": ("peitoral_antipuxao", "provável"),
}
PRODUTO_PARA_CHAVE = {produto: chave for chave, (produto, _) in MAPA_PRODUTOS.items()}


@lru_cache(maxsize=1)
def carregar_site() -> dict:
    return json.loads(ARQUIVO.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def indice_por_raca_tarigs() -> dict[str, dict]:
    """raça TARIGS -> entrada do breedSizes (a primeira que aparecer no arquivo)."""
    indice = {}
    for item in carregar_site().values():
        raca = MAPA_RACAS.get(item.get("en_name", "").strip())
        if raca and raca not in indice:
            indice[raca] = item
    return indice


def tamanho_no_site(raca_tarigs: str, tipo_produto: str) -> str | None:
    """Tamanho que o site indica para a raça/produto, ou None se não houver referência."""
    item = indice_por_raca_tarigs().get(raca_tarigs)
    chave = PRODUTO_PARA_CHAVE.get(tipo_produto)
    if item is None or chave is None:
        return None
    valor = (item.get(chave) or ["-"])[0].strip().upper()
    return None if valor in ("", "-") else valor
