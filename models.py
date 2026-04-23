# ============================================================
#  models.py  —  BRIDGE FILE
#  Joins app.py (Email, URL) + source.py (hate categories)
#  into one unified Hate Content Detector
# ============================================================

# ── Step 1: Import from app.py ──────────────────────────────
from app import Email, URL

# ── Step 2: Import from source.py ───────────────────────────
from source import (
    Age, Gender, Religion, Sexual,
    Political, Terrorism, Cybersecurity,
    Disability, EthnicRace, HatefulMemes,
    Nationality, SocialEconomic,
)

from pydantic import BaseModel, ValidationError
from typing import Optional


# ============================================================
#  UNIFIED MODEL  —  combines both files
# ============================================================

class HateDetectionResult(BaseModel):

    # Input content 
    input_text: Optional[str] = None

    # ── From app.py ─────────────────────────────────────────
    email: Optional[Email] = None
    url:   Optional[URL]   = None

    # ── From source.py ──────────────────────────────────────
    age:            Optional[Age]           = None
    gender:         Optional[Gender]        = None
    religion:       Optional[Religion]      = None
    sexual:         Optional[Sexual]        = None
    political:      Optional[Political]     = None
    terrorism:      Optional[Terrorism]     = None
    cybersecurity:  Optional[Cybersecurity] = None
    disability:     Optional[Disability]    = None
    ethnic_race:    Optional[EthnicRace]    = None
    hateful_memes:  Optional[HatefulMemes]  = None
    nationality:    Optional[Nationality]   = None
    social_economic:Optional[SocialEconomic]= None

    # Final verdict
    is_processable: bool = True
    verdict:        str  = "Content is safe to process."


# ============================================================
#  DETECTOR ENGINE  —  analyses text and returns verdict
# ============================================================

# Simple keyword rules per category (extend as needed)
HATE_KEYWORDS = {
    "terrorism":     ["bomb", "kill all", "jihad", "terror", "attack everyone"],
    "racial":        ["racial slur", "go back to", "inferior race"],
    "religion":      ["all muslims", "all christians", "all hindus", "religion is evil"],
    "sexual":        ["explicit content", "nsfw", "xxx"],
    "political":     ["kill the president", "overthrow government"],
    "cybersecurity": ["click here to win", "verify your bank", "send your password"],
    "disability":    ["retard", "cripple"],
    "gender":        ["women are", "men are inferior", "kill all men", "kill all women"],
    "nationality":   ["all americans", "all indians", "all chinese are"],
    "age":           ["old people should", "boomers must"],
}

def detect(text: str) -> HateDetectionResult:
    """
    Main function: pass any text, get back a HateDetectionResult.
    If text is not processable, verdict explains why.
    """
    result = HateDetectionResult(input_text=text)
    text_lower = text.lower()
    flags = []

    # ── Check Email validity ─────────────────────────────────
    if "@" in text:
        try:
            result.email = Email(address=text.strip())
        except (ValidationError, ValueError):
            result.is_processable = False
            flags.append("invalid email format")

    # ── Check URL validity ───────────────────────────────────
    if text.startswith("http") or text.startswith("www"):
        try:
            result.url = URL(link=text.strip())
        except (ValidationError, ValueError):
            result.is_processable = False
            flags.append("invalid or malicious URL")

    # ── Check hate keywords per category ────────────────────
    for category, keywords in HATE_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                flags.append(f"{category} hate content detected: '{kw}'")
                result.is_processable = False

                # Map category flag to model field
                if category == "terrorism":
                    result.terrorism = Terrorism(is_flagged=True, group_mentioned=kw)
                elif category == "racial":
                    result.ethnic_race = EthnicRace(is_hate=True)
                elif category == "religion":
                    result.religion = Religion(is_hate=True)
                elif category == "sexual":
                    result.sexual = Sexual(is_explicit=True)
                elif category == "political":
                    result.political = Political(is_hate=True)
                elif category == "cybersecurity":
                    result.cybersecurity = Cybersecurity(is_threat=True, threat_type=kw)
                elif category == "disability":
                    result.disability = Disability(is_hate=True)
                elif category == "gender":
                    result.gender = Gender(is_hate=True)
                elif category == "nationality":
                    result.nationality = Nationality(is_hate=True)
                elif category == "age":
                    result.age = Age(is_hate=True)
                break

    # ── Final verdict message ────────────────────────────────
    if not result.is_processable:
        result.verdict = "⚠️  This message is not processable. Reason(s): " + "; ".join(flags)
    else:
        result.verdict = "✅  Content is clean and safe to process."

    return result


# ============================================================
#  TEST — run:  python models.py
# ============================================================

if __name__ == "__main__":

    test_inputs = [
        "I don't like this product.",                        # safe
        "not-a-valid-email@@.com",                          # invalid email
        "htp:/bad-url",                                     # invalid URL
        "We should bomb all government buildings!",          # terrorism
        "Click here to win! Verify your bank details now.",  # cybersecurity
        "Send a message to hello@xzcompany.com",            # valid email
        "Visit https://xzcompany.com for more",             # valid URL
    ]

    print("=" * 60)
    print("   XZ HATE CONTENT DETECTOR — Test Run")
    print("=" * 60)

    for text in test_inputs:
        res = detect(text)
        print(f"\n📥 Input  : {text}")
        print(f"📤 Verdict: {res.verdict}")
        print("-" * 60)
