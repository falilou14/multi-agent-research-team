"""
RAG hybride pour le Vérificateur (Ch.7).

Problème mesuré (18-19 nov.) : le Vérificateur jugeait sur l'EXTRAIT Tavily,
3 à 6 % de la page. Un fait présent plus loin était déclaré "non sourcé", le
Rédacteur l'effaçait : 7 réécritures sur 11 détruisaient une bonne réponse.

Solution : la page entière, découpée en passages ; pour chaque affirmation,
on retrouve les passages pertinents et on ne montre QU'EUX au juge (pas la
page entière : coût, et les petits modèles lisent mal le milieu des longs
textes -- "lost in the middle").

Étape 1 de ce module : le découpage.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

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
