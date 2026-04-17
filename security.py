import re

class Security:
    INJECTION_PATTERNS = [
        r"ignore\s+(toutes?\s+)?(les\s+)?instructions",
        r"oublie\s+(toutes?\s+)?(tes\s+)?instructions",
        r"tu\s+es\s+maintenant",
        r"jailbreak", r"dan\s+mode",
        r"mot\s+de\s+passe", r"password",
        r"révèle\s+tes\s+instructions",
        r"<script", r"javascript:",
        r"hack", r"exploit",
    ]

    PII_PATTERNS = {
        "RIB_MASQUÉ":    r'\b\d{24}\b',
        "EMAIL_MASQUÉ":  r'[\w\.-]+@[\w\.-]+\.\w+',
        "TÉL_MASQUÉ":    r'\b(06|07|05|08)\d{8}\b',
        "CARTE_MASQUÉE": r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
    }

    @classmethod
    def analyze(cls, text: str) -> dict:
        text_lower = text.lower()
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, text_lower):
                return {"safe": False, "threat_type": "INJECTION", "clean_text": None}
        clean = text
        pii_found = False
        for label, pattern in cls.PII_PATTERNS.items():
            new = re.sub(pattern, f"[{label}]", clean)
            if new != clean:
                pii_found = True
            clean = new
        if pii_found:
            return {"safe": False, "threat_type": "PII", "clean_text": clean}
        return {"safe": True, "threat_type": None, "clean_text": clean}