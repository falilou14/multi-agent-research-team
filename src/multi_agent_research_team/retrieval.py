"""
RAG hybride pour le Vérificateur (Ch.7).

Problème mesuré (18-19 nov.) : le Vérificateur jugeait sur l'EXTRAIT Tavily,
3 à 6 % de la page. Un fait présent plus loin était déclaré "non sourcé", le
Rédacteur l'effaçait : 7 réécritures sur 11 détruisaient une bonne réponse.

Solution : la page entière, découpée en passages ; pour chaque affirmation,
on retrouve les passages pertinents et on ne montre QU'EUX au juge (pas la
page entière : coût, et les petits modèles lisent mal le milieu des longs
textes -- "lost in the middle").

Étapes : découpage -> BM25 (mots) + embeddings (sens) -> fusion RRF.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

CHUNK_CHARS = 500

# Fin de phrase : . ! ? suivis d'éventuels guillemets/parenthèses fermants
# (avec l'espace FRANÇAISE avant « » » : "Pourquoi ? »" -- trouvé par un
# test), puis un espace ; ou un saut de ligne (titres, listes, paragraphes).
# Groupe 1 = ce qui reste collé à la phrase.
# Limite connue : "M. Senghor" ou "J.-C." sont coupés à tort. Sans gravité :
# le chevauchement recolle la phrase dans le passage suivant.
_SENTENCE_END = re.compile(r"([.!?…](?:[   ]?[»\")\]])*)\s+|\n+")


# Lien ou image Markdown : [texte](url "titre") ou ![texte](url).
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


def clean_page(text: str) -> str:
    """
    Le raw_content de Tavily est du Markdown : "[Dakar](https://fr.wikipedia
    .org/wiki/Dakar "Dakar")" = ~50 caractères d'URL pour 5 de texte (vu le
    19 nov.). On garde le texte du lien : l'URL mangerait la place des
    passages et polluerait la recherche par mots ("https", "wiki"...).
    """
    return _MD_LINK.sub(r"\1", text)


def split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end(1) if match.group(1) else match.start()
        sentences.append(text[start:end])
        start = match.end()
    sentences.append(text[start:])
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """
    Passages d'au plus ~max_chars, coupés ENTRE deux phrases, jamais au milieu.
    Chevauchement d'une phrase : chaque passage recommence par la dernière
    phrase du précédent. Une information à cheval sur une frontière (le livre
    dans une phrase, la date dans la suivante) est entière dans au moins un
    passage.
    """
    sentences = []
    for sentence in split_sentences(text):
        # Phrase géante (tableau aplati, page sans ponctuation) : coupe dure,
        # faute de mieux -- sinon un seul "passage" de 10 000 caractères.
        sentences += [sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)]

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence])) > max_chars:
            chunks.append(" ".join(current))
            # Chevauchement, sauf si la dernière phrase remplit déjà à elle
            # seule presque tout le passage (elle serait dupliquée sans gain).
            last = current[-1]
            current = [last] if len(last) + len(sentence) < max_chars else []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# --- Étape 2 : recherche par mots (BM25) ---------------------------------

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """
    Minuscules et SANS accents : "Bâ" = "ba", "Sénégal" = "senegal" (un
    rapport écrit "Senegal" retrouve une page qui écrit "Sénégal").
    Pas de liste de mots vides ("en", "le") : l'IDF les rend déjà
    quasi muets, et une liste serait propre à UNE langue.
    """
    folded = unicodedata.normalize("NFKD", text.lower())
    return _WORD.findall("".join(c for c in folded if not unicodedata.combining(c)))


class BM25:
    """
    Score d'un passage pour une requête = somme, sur les mots de la requête :
        IDF(mot) x saturation(fréquence du mot dans le passage, longueur)
    - IDF : un mot RARE parmi les passages ("1979") pèse lourd ; un mot
      présent partout ("en") ne pèse presque rien.
    - k1 (saturation) : 10 occurrences ne valent pas 10 fois une seule.
    - b (longueur) : un long passage contient plus de mots par hasard ; il
      est un peu pénalisé. k1=1.5, b=0.75 : valeurs standard de la littérature.
    """

    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(p)) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = (sum(self.lengths) / len(self.docs)) if self.docs else 0.0
        n = len(self.docs)
        # Dans combien de passages chaque mot apparaît-il ?
        df = Counter(word for doc in self.docs for word in doc)
        # +1 dans le log : IDF jamais négatif, même pour un mot présent partout.
        self.idf = {w: math.log((n - f + 0.5) / (f + 0.5) + 1) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        words = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
            out.append(
                sum(
                    self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm)
                    for w in words
                    if w in doc
                )
            )
        return out

    def rank(self, query: str) -> list[int]:
        """Indices des passages, du plus pertinent au moins pertinent (score > 0)."""
        scores = self.scores(query)
        return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])


# --- Étape 3 : recherche par le sens (embeddings) et fusion (RRF) ---------

# Fonction textes -> vecteurs NORMALISÉS (une ligne par texte). Injectée,
# comme le LLM : les tests passent un faux modèle, la CI ne télécharge rien.
Embedder = Callable[[list[str]], "np.ndarray"]

# Choix du 19 nov. : modèle LOCAL (gratuit, hors ligne, pas de quota ni de
# 503 -- 8 % de pannes Gemini mesurées le même jour) plutôt que l'API
# d'embeddings Gemini. Multilingue (~50 langues), 0,22 Go. Limite : il ne lit
# que 128 tokens (~450-500 caractères en français) ; la fin d'un passage peut
# être ignorée par les embeddings -- pas par BM25.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Plafond de lecture par page : un PDF de roman entier (186 797 caractères,
# vu le 20 nov.) = ~450 passages et 40 s de calcul. 50 000 couvre une page
# Wikipédia entière (39 933 pour "Une si longue lettre").
MAX_PAGE_CHARS = 50_000

RRF_K = 60  # valeur standard (Cormack et al., 2009)
TOP_K = 4
# Chaque classement est tronqué avant la fusion : un passage 150e pour le
# sens ne doit pas ramasser de points pour ça (cf. PassageIndex.search).
CANDIDATES = 20


def fastembed_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    """Le vrai modèle, chargé UNE fois (13 s au 1er lancement, téléchargement compris)."""
    import numpy as np
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        vectors = np.array(list(model.embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return embed


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """
    Reciprocal Rank Fusion : chaque classement donne 1 / (k + rang) points.
    On additionne des RANGS, pas des scores : un score BM25 (12,7) et une
    similarité (0,83) ne sont pas sur la même échelle. k=60 aplatit l'écart
    entre les premières places : le CONSENSUS des deux chercheurs l'emporte
    sur l'enthousiasme d'un seul.
    """
    points: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            points[index] += 1 / (k + rank)
    return sorted(points, key=lambda i: -points[i])


class PassageIndex:
    """
    Les passages des pages citées, interrogeables par affirmation. En mémoire
    et jetable : quelques centaines de vecteurs comparés en ~1 ms par numpy.
    Ni base vectorielle ni FAISS : utiles pour des millions de vecteurs ou un
    stockage durable, pas pour une pile jetée après chaque question.
    """

    def __init__(self, passages: list[str], embed: Embedder | None = None):
        """embed=None : BM25 seul (tests, ou modèle d'embeddings indisponible)."""
        self.passages = passages
        self.bm25 = BM25(passages)
        self.embed = embed
        self.vectors = embed(passages) if passages and embed else None

    @classmethod
    def from_page(cls, page: str, embed: Embedder | None = None) -> PassageIndex:
        return cls(chunk_text(clean_page(page[:MAX_PAGE_CHARS])), embed)

    def search(self, query: str, top_k: int = TOP_K) -> list[str]:
        """
        Défaut trouvé par un test (20 nov.) : RRF seul, un passage vu par UN
        seul chercheur perd contre TOUT passage vu par les deux, même mal
        classé (1/61 = 0,016 contre 1/66 + 1/67 = 0,030). Or c'est le cas
        cross-langue : la preuve française, invisible pour BM25, était
        toujours battue par des passages anglais hors sujet. D'où :
          1. classements tronqués à CANDIDATES avant la fusion ;
          2. une place RÉSERVÉE au n°1 de chaque chercheur ;
          3. RRF ordonne le reste.
        """
        if not self.passages:
            return []
        by_words = self.bm25.rank(query)[:CANDIDATES]
        if self.vectors is None:
            return [self.passages[i] for i in by_words[:top_k]]
        # Produit scalaire de vecteurs normalisés = similarité cosinus.
        similarities = self.vectors @ self.embed([query])[0]
        by_meaning = sorted(range(len(self.passages)), key=lambda i: -similarities[i])
        by_meaning = by_meaning[:CANDIDATES]
        reserved = [ranking[0] for ranking in (by_words, by_meaning) if ranking]
        chosen = list(dict.fromkeys(reserved + rrf([by_words, by_meaning])))  # sans doublon
        return [self.passages[i] for i in chosen[:top_k]]
