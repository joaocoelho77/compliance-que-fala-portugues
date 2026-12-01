"""
Avalia só a BUSCA (não usa o Gemini, não precisa de chave).

Para cada pergunta do gabarito que deve ser respondida, confere se os artigos
esperados (coluna "fonte") aparecem entre os k trechos que a busca devolveu.

Como rodar, na pasta raiz do projeto:
    python -m tests.avaliar_busca
"""

import csv
import re
from pathlib import Path

from src.rag.busca import buscar

GABARITO = Path(__file__).resolve().parents[1] / "data" / "avaliacao" / "perguntas_avaliacao.csv"
K = 4


def fontes_esperadas(texto):
    """'03 Art. 4º e 5º; 02 Art. 2º' -> {'03 Art. 4º', '03 Art. 5º', '02 Art. 2º'}"""
    fontes = set()
    for parte in texto.split(";"):
        doc = re.search(r"\b(\d{2})\b", parte)
        if doc:
            for numero in re.findall(r"(\d+)º", parte):
                fontes.add(f"{doc.group(1)} Art. {numero}º")
    return fontes


def main():
    with open(GABARITO, encoding="utf-8") as f:
        perguntas = [p for p in csv.DictReader(f) if p["comportamento_esperado"] == "responder"]

    achou_alguma = achou_todas = 0
    for p in perguntas:
        esperadas = fontes_esperadas(p["fonte"])
        encontradas = [t["fonte"] for t in buscar(p["pergunta"], k=K)]
        acertos = esperadas & set(encontradas)

        achou_alguma += bool(acertos)
        achou_todas += acertos == esperadas
        status = "OK " if acertos == esperadas else ("PARCIAL" if acertos else "ERRO")
        print(f"{p['id']} {status:7} esperado={sorted(esperadas)} encontrado={encontradas}")

    n = len(perguntas)
    print(f"\nPerguntas avaliadas: {n} (top-{K})")
    print(f"Achou pelo menos uma fonte certa: {achou_alguma}/{n} ({achou_alguma / n:.0%})")
    print(f"Achou todas as fontes esperadas:  {achou_todas}/{n} ({achou_todas / n:.0%})")


if __name__ == "__main__":
    main()
