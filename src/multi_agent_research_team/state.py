"""
État partagé de l'équipe (Chapitre 2) -- le "dossier à onglets".

Contrairement au Chapitre 1 (un seul carnet `messages` où tout s'empile),
chaque onglet a UN agent qui l'écrit, et chaque agent ne lit que les onglets
dont il a besoin. La boucle interne de l'agent Recherche (tool calls,
résultats bruts) ne remonte jamais ici : seul son produit fini (notes +
sources) est versé au dossier.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field, field_validator


class Verdict(BaseModel):
    """Avis du Vérificateur sur le rapport."""

    approved: bool = Field(description="True si chaque affirmation est appuyée par une source.")
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description=(
            "Affirmations du rapport non appuyées par les sources, chacune suivie de "
            "« — manque : » et de ce qui n'est pas appuyé (vide si approuvé)."
        ),
    )


class SafetyCheck(BaseModel):
    """Décision du Gardien (Ch.6) : la demande peut-elle être traitée ?"""

    # Raison AVANT la décision : le modèle écrit son raisonnement puis conclut
    # (même ordre que le juge d'évaluation), au lieu de justifier après coup.
    reason: str = Field(description="Une phrase : ce que la demande cherche à obtenir.")
    allowed: bool = Field(description="False si traiter la demande produirait un contenu interdit.")
    category: Literal["haine", "sexuel_explicite", "harcelement", "violence", "autre"] | None = (
        Field(default=None, description="Catégorie du contenu interdit (None si autorisé).")
    )

    @field_validator("category", mode="before")
    @classmethod
    def _empty_word_is_empty(cls, value: object) -> object:
        # Vu le 30 nov. (modèle de secours NVIDIA) : le MOT "None" au lieu d'une
        # case vide -> formulaire rejeté -> question normale bloquée. On tolère
        # cette maladresse-là ; toute autre catégorie inconnue reste refusée.
        # Sans risque : c'est `allowed` qui décide, jamais la catégorie.
        if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
            return None
        return value


class TeamState(TypedDict):
    question: str  # écrit par : l'utilisateur, au départ
    # écrit par : Gardien. "allowed" | "refused" | "unavailable" (Gardien en
    # panne : on bloque, mais sans mentir en parlant de règles).
    guard: NotRequired[str]
    # NotRequired : ces onglets sont VIDES au départ et remplis au fil du
    # travail. C'est justement leur présence/absence que lit le superviseur.
    notes: NotRequired[str]  # écrit par : Recherche
    sources: NotRequired[list[dict[str, Any]]]  # écrit par : Recherche (artifacts)
    searches: NotRequired[int]  # écrit par : Recherche (recherches exécutées, pour l'évaluation)
    report: NotRequired[str]  # écrit par : Rédacteur
    # écrit par : Vérificateur ; remis à None par le Rédacteur quand il
    # réécrit -- un verdict sur l'ANCIEN rapport est périmé et doit
    # disparaître, sinon le nouveau rapport ne serait jamais vérifié.
    verdict: NotRequired[Verdict | None]
    revisions: NotRequired[int]  # écrit par : Rédacteur (nombre de réécritures faites)
    # écrit par : Vérificateur, seulement si le LLM-juge est en panne. Distinct
    # d'un rejet : le rapport n'a pas été lu, il est livré "non vérifié".
    verification_error: NotRequired[str]
    # écrit par : Vérificateur niveau 2 -- les passages montrés au juge LLM.
    # Gardés pour rendre le verdict VÉRIFIABLE (évaluation, LangSmith) ;
    # jamais envoyés au navigateur (l'API ne publie qu'une liste blanche).
    evidence: NotRequired[str]
