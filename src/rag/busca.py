"""
Etapa 2 do RAG: buscar os trechos mais relevantes para uma pergunta.

Usamos o BM25, um algoritmo clássico de busca por palavras-chave (é a base
de muitos buscadores). Ele dá mais pontos a um trecho quando:
  - as palavras da pergunta aparecem nele;
  - essas palavras são raras no conjunto (ex.: "carência" vale mais que "cotas");
  - o trecho não é longo demais.
Não precisa de internet nem de chave de API, então é rápido e reproduzível.
"""

import math
import re
import unicodedata
from collections import Counter

from src.rag.documentos import carregar_trechos

# Palavras muito comuns que não ajudam a diferenciar trechos
STOPWORDS = set("""
a o as os um uma uns umas de do da dos das em no na nos nas por para pra com
sem e ou que se ao aos à às é ser sao foi tem ter ha eu meu minha meus minhas
voce seu sua seus suas ele ela isso esse essa este esta qual quais quanto
quantos quanta quantas como quando onde porque por que mais menos ja so nao
sim me te lhe nem pelo pela pelos pelas posso pode podem vou vai
""".split())

# Sinônimos simples: palavras que o investidor usa x palavras dos documentos
SINONIMOS = {
    "herdeiro": ["beneficiario", "sucessao"],
    "herdeiros": ["beneficiario", "sucessao"],
    "morrer": ["falecimento", "sucessao"],
    "falecer": ["falecimento", "sucessao"],
    "vender": ["resgate", "mercado", "secundario"],
    "sacar": ["resgate"],
    "dinheiro": ["resgate", "liquidacao"],
    "investir": ["elegibilidade", "aporte"],
    "custo": ["taxa"],
    "custos": ["taxa"],
    "pais": ["jurisdicao"],
    "paises": ["jurisdicao"],
    "bloqueada": ["bloqueio"],
    "bloqueado": ["bloqueio"],
}


def normalizar(texto):
    """Minúsculas e sem acentos: 'Carência' -> 'carencia'."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def tokenizar(texto, expandir=False):
    """Quebra o texto em palavras úteis (sem acento, sem stopwords)."""
    palavras = re.findall(r"[a-z0-9]+(?:-[0-9]+)?", normalizar(texto))
    tokens = []
    for p in palavras:
        if p in STOPWORDS:
            continue
        # Radical simples: compara só as 6 primeiras letras, assim
        # "transferir", "transferência" e "transferências" viram "transf"
        tokens.append(p[:6])
        if expandir:
            tokens.extend(s[:6] for s in SINONIMOS.get(p, []))
    return tokens


class BuscadorBM25:
    def __init__(self, trechos, k1=1.5, b=0.75):
        self.trechos = trechos
        self.k1, self.b = k1, b
        # O texto indexado inclui o título do documento e do artigo,
        # assim "taxa de administração" acha o artigo com esse título.
        self.docs = [tokenizar(f"{t['titulo']} {t['texto']}") for t in trechos]
        self.contagens = [Counter(d) for d in self.docs]
        self.media_tamanho = sum(len(d) for d in self.docs) / len(self.docs)
        # Em quantos trechos cada palavra aparece (para calcular a raridade)
        aparece_em = Counter(p for d in self.docs for p in set(d))
        n = len(self.docs)
        self.idf = {p: math.log(1 + (n - f + 0.5) / (f + 0.5)) for p, f in aparece_em.items()}

    def pontuar(self, i, termos):
        contagem, tamanho = self.contagens[i], len(self.docs[i])
        nota = 0.0
        for termo in termos:
            tf = contagem.get(termo, 0)
            if tf == 0:
                continue
            ajuste = self.k1 * (1 - self.b + self.b * tamanho / self.media_tamanho)
            nota += self.idf[termo] * tf * (self.k1 + 1) / (tf + ajuste)
        return nota

    def buscar(self, pergunta, k=4):
        """Devolve os k trechos mais relevantes, cada um com a sua nota."""
        termos = tokenizar(pergunta, expandir=True)
        notas = [(self.pontuar(i, termos), i) for i in range(len(self.trechos))]
        notas.sort(reverse=True)
        return [
            {**self.trechos[i], "nota": round(nota, 2)}
            for nota, i in notas[:k]
            if nota > 0
        ]


# Um buscador pronto para usar: from src.rag.busca import buscar
_buscador = None


def buscar(pergunta, k=4):
    global _buscador
    if _buscador is None:
        _buscador = BuscadorBM25(carregar_trechos())
    return _buscador.buscar(pergunta, k)


if __name__ == "__main__":
    # Teste rápido: python -m src.rag.busca "Qual o prazo de carência?"
    import sys

    pergunta = " ".join(sys.argv[1:]) or "Qual o prazo de carência?"
    for t in buscar(pergunta):
        print(f"{t['nota']:>6}  [{t['fonte']}] {t['texto'][:90]}")
