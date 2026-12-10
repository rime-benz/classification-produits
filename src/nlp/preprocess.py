"""Prétraitement du texte (désignation + description)."""
from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_SPACES = re.compile(r"\s+")


def strip_html(text: str) -> str:
    """Retire les balises HTML et décode les entités (&amp;, &#39;, &nbsp;...).

    On décode avant ET après le retrait des balises car le jeu contient des
    entités doublement encodées (ex. '&amp;eacute;', '&lt;br /&gt;').
    """
    text = html.unescape(html.unescape(text))
    text = _TAG.sub(" ", text)
    return html.unescape(text)


def fix_mojibake(text: str) -> str:
    """Répare l'UTF-8 lu comme cp1252/latin-1 (ex. 'NÃ Â°' pour 'N°'), fréquent dans ce jeu.

    La réparation n'est tentée que si le texte contient des marqueurs typiques ('Ã', 'Â') ;
    en cas d'échec on garde le texte d'origine.
    """
    if "Ã" not in text and "Â" not in text:
        return text
    for enc in ("cp1252", "latin-1"):
        try:
            return text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def normalize(text: str, lowercase: bool = True) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _URL.sub(" ", text)
    text = text.replace("\xa0", " ").replace("’", "'")
    if lowercase:
        text = text.lower()
    return _SPACES.sub(" ", text).strip()


def clean_text(text: str | float | None, lowercase: bool = True) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return normalize(strip_html(fix_mojibake(str(text))), lowercase)


def build_text(designation: str, description: str, lowercase: bool = True) -> tuple[str, bool]:
    """Concatène désignation et description nettoyées.

    Les descriptions vides (~35 % du jeu) ne produisent aucun bruit : le texte
    se réduit à la désignation. On renvoie aussi un indicateur `has_description`.
    Si la description ne fait que répéter la désignation, on ne la duplique pas.
    """
    d = clean_text(designation, lowercase)
    desc = clean_text(description, lowercase)
    has_desc = bool(desc)
    if not has_desc or desc == d:
        return d, has_desc
    return f"{d} . {desc}", has_desc


def add_text_columns(df: pd.DataFrame, lowercase: bool = True) -> pd.DataFrame:
    df = df.copy()
    res = [build_text(a, b, lowercase) for a, b in zip(df["designation"], df["description"])]
    df["text"] = [r[0] for r in res]
    df["has_description"] = [r[1] for r in res]
    return df
