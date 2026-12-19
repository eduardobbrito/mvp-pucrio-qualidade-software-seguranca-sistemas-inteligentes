"""
Script que escrevi para gerar as bases do MVP de recomendação de tamanho Zee.Dog.

Saídas (pasta data/):
  * racas_tarigs.csv          -> 1 linha por raça: faixas min/max e médias de
                                 peso, altura, pescoço, comprimento e tórax,
                                 cruzadas com AKC, Doggo Dimensions e Pet Data Set.
  * dataset_zeedog_racas.csv  -> dataset tabular de CLASSIFICAÇÃO: cães sintéticos
                                 amostrados dentro das faixas de cada raça x os 8
                                 produtos Zee.Dog, rotulados pela regra de negócio
                                 (+2 cm de folga e desempate por conforto) sobre as
                                 medidas reais; as features trazem erro de medição.

Fontes (cópias em data/raw/):
  * TARIGS  https://tarigs.com/size-table-dog/          (tabela principal)
  * AKC     https://tmfilho.github.io/akcdata/          (altura/peso, 277 raças)
  * Doggo   https://github.com/PizzaMyHeart/doggo-dimensions (altura/comprimento)
  * Pet     https://github.com/IvanJoskic/pet-data-set  (peso/altura médios)

Uso:
    python gerar_dataset.py                 # padrão: 24 cães por raça, seed 42
    python gerar_dataset.py --caes 40 --seed 7
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from regras_zeedog import FOLGA_CM, TIPOS_PRODUTO, recomendar_por_regra

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUT = BASE / "data"

MEDIDAS = ["peso", "altura", "pescoco", "comprimento", "torax"]

# Nome em português exibido no front-end
NOMES_PT = {
    "Afghan Hound": "Galgo Afegão",
    "Airedale Terrier": "Airedale Terrier",
    "American Staffordshire Terrier": "American Staffordshire Terrier",
    "Australian Shepherd": "Pastor Australiano",
    "Borzoi": "Borzoi",
    "Basset Hound": "Basset Hound",
    "Beagle": "Beagle",
    "Bearded Collie": "Bearded Collie",
    "Briard": "Briard",
    "Bernese Mountain Dog": "Boiadeiro Bernês",
    "Saint Bernard": "São Bernardo",
    "Old English Sheepdog": "Old English Sheepdog (Bobtail)",
    "Border Collie": "Border Collie",
    "Boxer": "Boxer",
    "Bull Terrier": "Bull Terrier",
    "Cairn Terrier": "Cairn Terrier",
    "Chihuahua": "Chihuahua",
    "Chow Chow": "Chow Chow",
    "Cocker Spaniel": "Cocker Spaniel",
    "Collie": "Collie",
    "Dachshund": "Dachshund (Salsicha)",
    "Dalmatian": "Dálmata",
    "German Longhaired Pointer": "Pointer Alemão de Pelo Longo",
    "Great Dane": "Dogue Alemão",
    "German Hunt Terrier": "Terrier Alemão de Caça",
    "German Shepherd": "Pastor Alemão",
    "Doberman": "Dobermann",
    "Fox Terrier": "Fox Terrier",
    "French Bulldog": "Buldogue Francês",
    "Golden Retriever": "Golden Retriever",
    "Greyhound": "Greyhound",
    "Havanese": "Havanês",
    "Hovawart": "Hovawart",
    "Irish Red Setter": "Setter Irlandês",
    "Irish Wolfhound": "Wolfhound Irlandês",
    "Jack Russell Terrier": "Jack Russell Terrier",
    "Miniature and Medium Poodle": "Poodle Médio",
    "Miniature Spitz": "Spitz Alemão Anão (Lulu)",
    "Labrador Retriever": "Labrador Retriever",
    "Leonberger": "Leonberger",
    "Lhasa Apso": "Lhasa Apso",
    "Maltese": "Maltês",
    "Mastiff": "Mastiff",
    "Pug": "Pug",
    "Small Münsterländer": "Pequeno Münsterländer",
    "Large Münsterländer": "Grande Münsterländer",
    "Newfoundland": "Terra-Nova",
    "Parson Russell Terrier": "Parson Russell Terrier",
    "Pekingese": "Pequinês",
    "Rhodesian Ridgeback": "Rhodesian Ridgeback",
    "Rottweiler": "Rottweiler",
    "Medium Schnauzer": "Schnauzer Médio",
    "Scottish Terrier": "Scottish Terrier",
    "Shih Tzu": "Shih Tzu",
    "Siberian Husky": "Husky Siberiano",
    "Shetland Sheepdog": "Pastor de Shetland (Sheltie)",
    "Staffordshire Bull Terrier": "Staffordshire Bull Terrier",
    "West Highland White Terrier": "West Highland White Terrier (Westie)",
    "Whippet": "Whippet",
    "German Spitz": "Spitz Alemão Lobo (Wolfspitz)",
    "Yorkshire Terrier": "Yorkshire Terrier",
    "Miniature Pinscher": "Pinscher Miniatura",
    "Miniature Poodle": "Poodle Toy/Miniatura",
    "Miniature Schnauzer": "Schnauzer Miniatura",
    "Pomeranian": "Lulu da Pomerânia",
}

# Nome TARIGS -> nome AKC (quando diferente)
MAPA_AKC = {
    "Doberman": "Doberman Pinscher",
    "Irish Red Setter": "Irish Setter",
    "German Shepherd": "German Shepherd Dog",
    "Fox Terrier": "Wire Fox Terrier",
    "Miniature and Medium Poodle": "Poodle (Miniature)",
    "Miniature Poodle": "Poodle (Toy)",
    "Small Münsterländer": "Small Munsterlander Pointer",
    "Medium Schnauzer": "Standard Schnauzer",
    "Jack Russell Terrier": "Russell Terrier",
    "German Spitz": "Keeshond",
    "Miniature Spitz": "Pomeranian",
}
# Nome TARIGS -> nome Doggo Dimensions (quando diferente)
MAPA_DOGGO = {
    "Doberman": "Doberman Pinscher",
    "German Longhaired Pointer": "German Pointer",
    "Medium Schnauzer": "Standard Schnauzer",
}


# ---------------------------------------------------------------------------
# 1) Parsing da tabela TARIGS
# ---------------------------------------------------------------------------
_NUM = r"(\d+(?:[.,]\d+)?)"


def parse_faixa(texto: str):
    """'23 – 27 kg' -> (23, 27, 'faixa'); 'up to 22 cm' -> (None, 22, 'ate');
    'approx. 40 kg' -> (37, 43, 'aprox'); vazio/'varies' -> (None, None, 'ausente')."""
    t = (texto or "").strip().lower().replace(",", ".")
    m = re.match(rf"{_NUM}\s*[–-]\s*{_NUM}", t)
    if m:
        return float(m.group(1)), float(m.group(2)), "faixa"
    m = re.match(rf"up to\s*{_NUM}", t)
    if m:
        return None, float(m.group(1)), "ate"
    m = re.match(rf"approx\.?\s*{_NUM}", t)
    if m:
        v = float(m.group(1))
        return round(v * 0.925, 1), round(v * 1.075, 1), "aprox"  # premissa: ±7,5%
    return None, None, "ausente"


def carregar_tarigs() -> pd.DataFrame:
    linhas = []
    for linha in (RAW / "tarigs_size_table.txt").read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        partes = (linha.split("|") + [""] * 6)[:6]
        reg = {"raca": partes[0].strip()}
        for nome, txt in zip(MEDIDAS, partes[1:]):
            lo, hi, tipo = parse_faixa(txt)
            reg[f"{nome}_min"], reg[f"{nome}_max"], reg[f"{nome}_origem"] = lo, hi, tipo
        linhas.append(reg)
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# 2) Cruzamento com AKC, Doggo Dimensions e Pet Data Set
# ---------------------------------------------------------------------------
def cruzar_fontes(df: pd.DataFrame) -> pd.DataFrame:
    akc = pd.read_csv(RAW / "akc-data-latest.csv")
    akc = akc.rename(columns={akc.columns[0]: "breed"}).set_index("breed")
    doggo = pd.read_csv(RAW / "doggo_dimensions.csv").set_index("breed")
    pet = pd.read_csv(RAW / "pet-set.csv")
    pet = pet[pet["species"] == "Dog"].groupby("breedname")[["weight", "height"]].mean()

    for col in [
        "akc_altura_min",
        "akc_altura_max",
        "akc_peso_min",
        "akc_peso_max",
        "doggo_comprimento_min",
        "doggo_comprimento_max",
        "pet_peso_medio",
        "pet_altura_media",
    ]:
        df[col] = np.nan
    for i, r in df.iterrows():
        nome_akc = MAPA_AKC.get(r.raca, r.raca)
        if nome_akc in akc.index:
            a = akc.loc[nome_akc]
            df.loc[i, ["akc_altura_min", "akc_altura_max", "akc_peso_min", "akc_peso_max"]] = [
                a.min_height,
                a.max_height,
                a.min_weight,
                a.max_weight,
            ]
        nome_doggo = MAPA_DOGGO.get(r.raca, r.raca)
        if nome_doggo in doggo.index:
            d = doggo.loc[nome_doggo]
            df.loc[i, ["doggo_comprimento_min", "doggo_comprimento_max"]] = [d.length_min, d.length_max]
        nome_pet = "German Shepherd" if r.raca == "German Shepherd" else r.raca
        if nome_pet in pet.index:
            df.loc[i, ["pet_peso_medio", "pet_altura_media"]] = pet.loc[nome_pet].values
    return df


def completar_lacunas(df: pd.DataFrame) -> pd.DataFrame:
    """Preenche valores ausentes/parciais da TARIGS com as outras fontes ou por regressão."""
    df["imputacoes"] = ""

    def anota(i, texto):
        df.loc[i, "imputacoes"] = (df.loc[i, "imputacoes"] + "; " + texto).strip("; ")

    for i, r in df.iterrows():
        # "até X": mínimo vem da AKC (se menor que X) ou 70% de X
        for med, akc_min in [("altura", r.akc_altura_min), ("peso", r.akc_peso_min)]:
            if r[f"{med}_origem"] == "ate":
                hi = r[f"{med}_max"]
                lo = akc_min if pd.notna(akc_min) and akc_min < hi else round(hi * 0.7, 1)
                df.loc[i, f"{med}_min"] = round(float(lo), 1)
                anota(i, f"{med}_min via {'AKC' if pd.notna(akc_min) and akc_min < hi else '70% do máximo'}")

    # Peso ausente ("varies significantly"): faixa AKC da raça mapeada
    for i, r in df[df.peso_origem == "ausente"].iterrows():
        if pd.notna(r.akc_peso_min):
            df.loc[i, ["peso_min", "peso_max"]] = [
                round(r.akc_peso_min, 1),
                round(max(r.akc_peso_max, r.akc_peso_min * 1.5), 1),
            ]
            anota(i, "peso via AKC")

    # Tórax ausente: regressão linear tórax ~ pescoço + altura nas raças completas
    completas = df.dropna(subset=["torax_min", "torax_max", "pescoco_min", "altura_min"])
    for lado in ["min", "max"]:
        matriz = np.c_[np.ones(len(completas)), completas[f"pescoco_{lado}"], completas[f"altura_{lado}"]]
        coef, *_ = np.linalg.lstsq(matriz, completas[f"torax_{lado}"].values, rcond=None)
        faltando = df[f"torax_{lado}"].isna()
        for i in df[faltando].index:
            df.loc[i, f"torax_{lado}"] = round(
                float(coef @ [1, df.loc[i, f"pescoco_{lado}"], df.loc[i, f"altura_{lado}"]]), 1
            )
            anota(i, f"torax_{lado} por regressão (pescoço+altura)")

    for med in MEDIDAS:
        df[f"{med}_medio"] = ((df[f"{med}_min"] + df[f"{med}_max"]) / 2).round(1)

    # Alerta de qualidade: pescoço médio >= 90% do tórax médio é anatomicamente atípico
    df["alerta_qualidade"] = np.where(
        df.pescoco_medio >= 0.9 * df.torax_medio, "pescoço próximo/maior que o tórax na fonte", ""
    )
    df.insert(1, "raca_pt", df.raca.map(NOMES_PT).fillna(df.raca))
    return df


# ---------------------------------------------------------------------------
# 3) Amostragem de cães sintéticos + rotulagem pela regra de negócio
# ---------------------------------------------------------------------------
def amostrar_caes(racas: pd.DataFrame, caes_por_raca: int, rng: np.random.Generator) -> pd.DataFrame:
    """Cada cão tem um 'porte' latente u~U(0,1) compartilhado entre as medidas
    (cães maiores tendem a ter todas as medidas maiores) + ruído individual."""
    regs = []
    for _, r in racas.iterrows():
        for _ in range(caes_por_raca):
            u = rng.uniform(0, 1)
            cao = {"raca": r.raca}
            for med in MEDIDAS:
                lo, hi = r[f"{med}_min"], r[f"{med}_max"]
                pos = np.clip(u + rng.normal(0, 0.2), 0, 1)
                cao[f"{med}_{'kg' if med == 'peso' else 'cm'}"] = round(lo + (hi - lo) * pos, 1)
            regs.append(cao)
    return pd.DataFrame(regs)


# Erro de medição do tutor com fita métrica (desvio-padrão). Premissa que documentei:
# circunferências ±1,5 cm, comprimento/altura ±2 cm, balança doméstica ±4% do peso.
RUIDO_MEDICAO = {"pescoco_cm": 1.5, "torax_cm": 1.5, "comprimento_cm": 2.0, "altura_cm": 2.0}
RUIDO_PESO_REL = 0.04


def medir_com_ruido(cao: dict, rng: np.random.Generator) -> dict:
    """Simula a medida informada pelo tutor: medida real + erro de medição."""
    medido = dict(cao)
    for col, sd in RUIDO_MEDICAO.items():
        medido[col] = round(max(cao[col] + rng.normal(0, sd), 5.0), 1)
    medido["peso_kg"] = round(max(cao["peso_kg"] * (1 + rng.normal(0, RUIDO_PESO_REL)), 0.5), 1)
    return medido


def rotular(caes: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """O rótulo vem das medidas REAIS (regra de negócio, +2 cm); as features são
    as medidas INFORMADAS (com ruído). Assim o problema deixa de ser uma cópia
    determinística da tabela e o modelo precisa lidar com incerteza de medição,
    como aconteceria com dados reais de clientes."""
    linhas = []
    for _, c in caes.iterrows():
        real = c.to_dict()
        for produto in TIPOS_PRODUTO:
            rec = recomendar_por_regra(produto, real)
            medido = medir_com_ruido(real, rng)
            linhas.append({**medido, "tipo_produto": produto, "encaixe": rec["encaixe"], "tamanho": rec["tamanho"]})
    cols = [
        "raca",
        "tipo_produto",
        "peso_kg",
        "altura_cm",
        "pescoco_cm",
        "comprimento_cm",
        "torax_cm",
        "encaixe",
        "tamanho",
    ]
    return pd.DataFrame(linhas)[cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caes", type=int, default=24, help="cães sintéticos por raça (padrão 24)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    racas = completar_lacunas(cruzar_fontes(carregar_tarigs()))
    cols_racas = (
        ["raca", "raca_pt"]
        + [f"{m}_{s}" for m in MEDIDAS for s in ("min", "max", "medio")]
        + [f"{m}_origem" for m in MEDIDAS]
        + [
            "akc_altura_min",
            "akc_altura_max",
            "akc_peso_min",
            "akc_peso_max",
            "doggo_comprimento_min",
            "doggo_comprimento_max",
            "pet_peso_medio",
            "pet_altura_media",
            "imputacoes",
            "alerta_qualidade",
        ]
    )
    racas = racas[cols_racas].round(2)
    racas.to_csv(OUT / "racas_tarigs.csv", index=False)

    rng = np.random.default_rng(args.seed)
    dataset = rotular(amostrar_caes(racas, args.caes, rng), rng)
    dataset.to_csv(OUT / "dataset_zeedog_racas.csv", index=False)

    print(
        f"racas_tarigs.csv: {len(racas)} raças "
        f"(AKC: {racas.akc_altura_min.notna().sum()}, Doggo: {racas.doggo_comprimento_min.notna().sum()}, "
        f"Pet: {racas.pet_peso_medio.notna().sum()} cruzadas)"
    )
    print(
        f"dataset_zeedog_racas.csv: {len(dataset)} linhas, folga de +{FOLGA_CM:g} cm aplicada, "
        "ruído de medição nas features"
    )
    print(dataset.groupby("tipo_produto")["tamanho"].value_counts().unstack(fill_value=0))
    print("Encaixe:", dataset.encaixe.value_counts().to_dict())


if __name__ == "__main__":
    main()
