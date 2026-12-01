"""
Etapa 1 do RAG: ler os documentos e dividir em pedaços (trechos).

Cada documento em data/documentos é um Markdown com artigos no formato
"**Art. 4º (Aporte).** texto..." (ou "**1. Pergunta?** resposta" no FAQ).
Aqui cada artigo vira um "trecho" com a sua fonte, para que a resposta
final consiga citar exatamente de onde veio a informação.
"""

import re
from pathlib import Path

# Pasta com os documentos oficiais (fictícios) do cenário
PASTA_DOCUMENTOS = Path(__file__).resolve().parents[2] / "data" / "documentos"

# Documentos que são FONTE de respostas. O 07 é a política do assistente:
# ele vira regra no prompt (ver assistente.py), não conteúdo para responder.
DOCUMENTOS_FONTE = ["01", "02", "03", "04", "05", "06"]

# Linha que começa um trecho: "**Art. 4º (Aporte).**" ou "**1. Quanto preciso...?**"
PADRAO_INICIO = re.compile(r"^\*\*(Art\.\s*\d+º|\d+\.)\s*(.*?)\*\*\s*(.*)$")


def carregar_trechos(pasta=PASTA_DOCUMENTOS, documentos=DOCUMENTOS_FONTE):
    """Lê os documentos e devolve uma lista de trechos (um por artigo).

    Cada trecho é um dicionário:
        {"doc": "01", "titulo": "Regulamento Geral...", "artigo": "Art. 4º",
         "fonte": "01 Art. 4º", "texto": "O aporte mínimo é de R$ 500,00..."}
    """
    trechos = []
    for arquivo in sorted(Path(pasta).glob("*.md")):
        doc = arquivo.name[:2]  # "01_regulamento_geral.md" -> "01"
        if doc not in documentos:
            continue

        titulo = ""
        atual = None  # trecho que está sendo montado

        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            linha = linha.strip()
            if not linha or linha.startswith(">"):  # pula linhas vazias e o aviso FICTÍCIO
                continue
            if linha.startswith("# "):
                titulo = linha[2:].strip()
                continue

            inicio = PADRAO_INICIO.match(linha)
            if inicio:
                # Começou um artigo novo: guarda o anterior e abre outro
                if atual:
                    trechos.append(atual)
                marcador, cabecalho, resto = inicio.groups()
                artigo = marcador if marcador.startswith("Art") else f"Item {marcador.rstrip('.')}"
                atual = {
                    "doc": doc,
                    "titulo": titulo,
                    "artigo": artigo,
                    "fonte": f"{doc} {artigo}",
                    "texto": f"{cabecalho} {resto}".strip(),
                }
            elif atual:
                # Linha de continuação (ex.: a lista de códigos E-101 a E-105)
                atual["texto"] += "\n" + linha

        if atual:
            trechos.append(atual)

    return trechos


if __name__ == "__main__":
    # Teste rápido: python -m src.rag.documentos
    for t in carregar_trechos():
        print(f"[{t['fonte']}] {t['texto'][:80]}")
