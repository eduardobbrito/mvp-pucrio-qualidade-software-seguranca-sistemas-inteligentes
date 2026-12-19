"""
Compara as recomendações do app (modelo de ML + regra) com o breedSizes.json
usado hoje no zeedog.com.br, raça a raça e produto a produto.

Uso:  python analises/comparar_breedsizes.py
Saída: analises/comparacao_breedsizes.csv + resumo no terminal
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from referencia_zeedog import MAPA_PRODUTOS, MAPA_RACAS  # noqa: E402
from regras_zeedog import ORDEM_TAMANHOS, recomendar_por_regra  # noqa: E402

FEATURES = ["tipo_produto", "peso_kg", "altura_cm", "pescoco_cm", "comprimento_cm", "torax_cm"]


def main():
    site = json.loads((BASE / "data" / "raw" / "breedSizes_zeedog.json").read_text(encoding="utf-8"))
    racas = pd.read_csv(BASE / "data" / "racas_tarigs.csv").set_index("raca")
    modelo = joblib.load(BASE / "modelo" / "modelo_zeedog.pkl")
    cols = {
        "peso": "peso_kg",
        "altura": "altura_cm",
        "pescoco": "pescoco_cm",
        "comprimento": "comprimento_cm",
        "torax": "torax_cm",
    }

    linhas = []
    for chave, item in site.items():
        raca = MAPA_RACAS.get(item.get("en_name", "").strip())
        if raca is None:
            continue
        medidas = {v: float(racas.loc[raca, f"{k}_medio"]) for k, v in cols.items()}
        for chave_site, (produto, certeza) in MAPA_PRODUTOS.items():
            tam_site = item.get(chave_site, ["-"])[0].upper()
            if tam_site in ("-", ""):
                continue  # o site não recomenda esse produto para a raça
            entrada = pd.DataFrame([{"tipo_produto": produto, **medidas}])[FEATURES]
            tam_app = str(modelo.predict(entrada)[0])
            tam_regra = recomendar_por_regra(produto, medidas)["tamanho"]
            dist = abs(ORDEM_TAMANHOS.index(tam_app) - ORDEM_TAMANHOS.index(tam_site))
            linhas.append(
                {
                    "raca_site": chave,
                    "raca_tarigs": raca,
                    "produto": produto,
                    "certeza_mapeamento": certeza,
                    "tamanho_site": tam_site,
                    "tamanho_app": tam_app,
                    "tamanho_regra": tam_regra,
                    "igual": tam_app == tam_site,
                    "diferenca_tamanhos": dist,
                    "direcao": "igual"
                    if dist == 0
                    else (
                        "app maior" if ORDEM_TAMANHOS.index(tam_app) > ORDEM_TAMANHOS.index(tam_site) else "app menor"
                    ),
                    **medidas,
                }
            )
    df = pd.DataFrame(linhas)
    df.to_csv(BASE / "analises" / "comparacao_breedsizes.csv", index=False)

    print(f"Raças em comum: {df.raca_site.nunique()} de {len(site)} | comparações raça×produto: {len(df)}\n")
    for nome, sub in [("Só mapeamentos certos", df[df.certeza_mapeamento == "certo"]), ("Certos + prováveis", df)]:
        print(
            f"{nome:26s} n={len(sub):3d}  iguais={sub.igual.mean():.1%}  "
            f"até 1 tamanho={(sub.diferenca_tamanhos <= 1).mean():.1%}"
        )
    print("\nPor produto:")
    print(
        df.groupby(["produto", "certeza_mapeamento"])
        .agg(
            n=("igual", "size"),
            iguais=("igual", "mean"),
            app_maior=("direcao", lambda s: (s == "app maior").mean()),
            app_menor=("direcao", lambda s: (s == "app menor").mean()),
        )
        .round(3)
    )
    raca = df.groupby("raca_site").igual.mean()
    print(
        f"\nRaças com 100% de concordância (certos+prováveis): {(raca == 1).sum()} de {len(raca)} "
        f"({(raca == 1).mean():.1%})"
    )
    print("Raças com menor concordância:\n", raca.sort_values().head(10).round(2))


if __name__ == "__main__":
    main()
