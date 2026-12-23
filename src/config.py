"""Central configuration and paths for ShopPulse DM."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

RAW_DATA_PATH = DATA_DIR / "online_retail_raw.csv"
CLEAN_DATA_PATH = DATA_DIR / "online_retail_clean.csv"
CUSTOMER_FEATURES_PATH = DATA_DIR / "customer_features.csv"
TEMPORAL_FEATURES_PATH = DATA_DIR / "temporal_features.csv"
RULES_APRIORI_PATH = DATA_DIR / "association_rules_apriori.csv"
RULES_FPGROWTH_PATH = DATA_DIR / "association_rules_fpgrowth.csv"
OUTLIER_TX_PATH = DATA_DIR / "outlier_transactions.csv"
OUTLIER_CUST_PATH = DATA_DIR / "outlier_customers.csv"
DB_PATH = DATA_DIR / "shoppulse.db"
RESULTS_JSON_PATH = REPORTS_DIR / "results.json"

# Temporal split boundary for leak-free predictive modeling
# Observation window: Dec 2010 - Aug 2011; Holdout target window: Sep 2011 - Dec 2011
SPLIT_DATE = "2011-09-01"
RANDOM_STATE = 42

# Academic metadata (Bahria University, Lahore Campus)
PROJECT_TITLE = "ShopPulse DM: E-Commerce Customer Intelligence & Revenue Mining Suite"
UNIVERSITY = "Bahria University, Lahore Campus"
DEPARTMENT = "Department of Computer Science"
COURSE = "Data Mining"
CLASS_SECTION = "BSIT-7-A"
CLO = "CLO4"
DATE_LABEL = "December 2026"
STUDENT_NAME = "Hana Khan"
ENROLLMENT_ID = "03-135232-024"

# Cohesive visual palette (Deep Navy / Slate / Teal / Coral / Amber)
PALETTE = {
    "navy": "#0F2B46",
    "blue": "#1D5B8F",
    "teal": "#0E9AA7",
    "emerald": "#1F9D6B",
    "amber": "#E09F3E",
    "coral": "#D95D39",
    "crimson": "#B23A48",
    "purple": "#5C4B8A",
    "slate": "#5B6B7C",
    "light_bg": "#F6F8FB",
    "grid": "#DCE3EC",
}

COLOR_LIST = [
    PALETTE["navy"],
    PALETTE["teal"],
    PALETTE["coral"],
    PALETTE["amber"],
    PALETTE["purple"],
    PALETTE["emerald"],
    PALETTE["blue"],
    PALETTE["crimson"],
]

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, SCREENSHOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
