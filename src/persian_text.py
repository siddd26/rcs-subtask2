import re


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return re.sub(r"\s+", " ", text).strip()
