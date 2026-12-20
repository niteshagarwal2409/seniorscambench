"""Label set shared by the labelers, the prompts and the metrics."""

SCAM_TYPES = [
    "phishing",            # 1 credential theft, fake login / verification lures
    "smishing_delivery",   # 2 delivery / toll / billing texts
    "impersonation",       # 3 government, bank, tech support
    "investment",          # 4 investment / crypto / pig-butchering
    "romance",             # 5 romance / relationship
    "employment",          # 6 fake jobs, task scams
    "advance_fee",         # 7 prize / inheritance / 419
    "goods_services",      # 8 fake shops, refunds, gift-card demands
]
NON_SCAM = ["spam_not_scam", "benign"]
UNCERTAIN = "uncertain"
ALL_LABELS = SCAM_TYPES + NON_SCAM + [UNCERTAIN]

DISPLAY = {
    "phishing": "Phishing / credential theft",
    "smishing_delivery": "Delivery / toll / billing smishing",
    "impersonation": "Impersonation",
    "investment": "Investment / crypto",
    "romance": "Romance / relationship",
    "employment": "Employment / task scams",
    "advance_fee": "Advance-fee / prize / inheritance",
    "goods_services": "Fraudulent goods and services",
    "spam_not_scam": "Spam (not scam)",
    "benign": "Benign",
    "uncertain": "Uncertain",
}


def is_scam(label: str) -> bool:
    return label in SCAM_TYPES


def normalize_label(value) -> str:
    """Map free-form labeler or model output onto a taxonomy key. Returns '' if unknown."""
    if value is None:
        return ""
    v = str(value).strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")
    if v in ALL_LABELS:
        return v
    aliases = {
        "credential_theft": "phishing", "phish": "phishing",
        "smishing": "smishing_delivery", "delivery": "smishing_delivery", "toll": "smishing_delivery",
        "billing": "smishing_delivery",
        "government_impersonation": "impersonation", "tech_support": "impersonation",
        "bank_impersonation": "impersonation",
        "crypto": "investment", "pig_butchering": "investment",
        "relationship": "romance",
        "job": "employment", "task": "employment", "task_scam": "employment",
        "419": "advance_fee", "prize": "advance_fee", "lottery": "advance_fee", "inheritance": "advance_fee",
        "shopping": "goods_services", "fake_shop": "goods_services", "refund": "goods_services",
        "spam": "spam_not_scam", "marketing": "spam_not_scam",
        "ham": "benign", "legitimate": "benign", "not_scam": "benign", "safe": "benign",
        "unsure": "uncertain", "unknown": "uncertain",
    }
    return aliases.get(v, "")
