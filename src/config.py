from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DIR / "stackoverflow_combined.csv"
PYTHON_DEBUG_POSTS_PATH = INTERIM_DIR / "python_debug_posts.csv"
LABELED_DATA_PATH = PROCESSED_DIR / "labeled_fix_patterns.csv"
RANKING_MODEL_PATH = PROCESSED_DIR / "ranking_model.pkl"
CALIBRATION_MODEL_PATH = PROCESSED_DIR / "calibration_model.pkl"

MIN_YEAR = 2020
TOP_K = 20
ABSTENTION_THRESHOLD = 0.15

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
RRF_K = 60

DEBUG_KEYWORDS = [
    "error",
    "exception",
    "traceback",
    "attributeerror",
    "typeerror",
    "importerror",
    "keyerror",
    "valueerror",
    "modulenotfounderror",
    "indexerror",
    "runtimeerror",
    "permissionerror",
    "filenotfounderror",
    "nameerror",
    "syntaxerror",
    "memoryerror",
    "oserror",
]

EXCLUDE_TITLE_PREFIXES = [
    "how do i",
    "how to",
    "what is",
    "how does",
    "equivalent of",
]

FIX_PATTERNS = [
    "import_module_issue",
    "none_undefined_access",
    "type_mismatch",
    "index_key_error",
    "async_misuse",
    "env_config_issue",
    "dependency_version_conflict",
    "serialization_parsing_error",
    "test_fixture_mismatch",
    "build_module_mismatch",
    "other",
]

STOPWORDS = frozenset([
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren", "arent", "as", "at", "be", "because",
    "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "couldn", "couldnt", "d", "did", "didn", "didnt", "do", "does",
    "doesn", "doesnt", "doing", "don", "dont", "down", "during", "each",
    "few", "for", "from", "further", "get", "got", "had", "hadn", "hadnt",
    "has", "hasn", "hasnt", "have", "haven", "havent", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "isn", "isnt", "it", "its", "itself",
    "just", "ll", "m", "ma", "me", "mightn", "mightnt", "more", "most",
    "mustn", "mustnt", "my", "myself", "needn", "neednt", "no", "nor",
    "not", "now", "o", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "re", "s", "same",
    "shan", "shant", "she", "should", "shouldn", "shouldnt", "so", "some",
    "such", "t", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "ve", "very", "was",
    "wasn", "wasnt", "we", "were", "weren", "werent", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with",
    "won", "wont", "would", "wouldn", "wouldnt", "y", "you", "your",
    "yours", "yourself", "yourselves", "use", "using", "used", "try",
    "trying", "tried", "want", "work", "working", "code", "like",
    "need", "know", "way", "make", "also", "one", "two", "new", "still",
])

PYTHON_EXCEPTIONS = frozenset([
    "attributeerror", "typeerror", "importerror", "keyerror", "valueerror",
    "modulenotfounderror", "indexerror", "runtimeerror", "permissionerror",
    "filenotfounderror", "nameerror", "syntaxerror", "memoryerror",
    "oserror", "zerodivisionerror", "stopiteration", "overflowerror",
    "recursionerror", "notimplementederror", "assertionerror",
    "unicodedecodeerror", "unicodeencodeerror", "connectionerror",
    "timeouterror", "aborterror",
])
