import re
import pandas as pd

from config import PYTHON_DEBUG_POSTS_PATH, LABELED_DATA_PATH


# Ordered from most specific to most general to reduce mislabeling.
PATTERN_RULES = [
    ("import_module_issue", [
        r"\bmodulenotfounderror\b",
        r"\bimporterror\b",
        r"\bno module named\b",
        r"\bcannot import name\b",
        r"\bcircular import\b",
        r"\bmodule.+not found\b",
        r"\bpackage.+not found\b",
    ]),

    ("test_fixture_mismatch", [
        r"\bpytest.+fixture\b",
        r"\bfixture.+not found\b",
        r"\bmock\.patch\b",
        r"\bunittest\.mock\b",
        r"\btest.+failed.+assert\b",
        r"\bparametrize\b",
    ]),

    ("async_misuse", [
        r"\bcoroutine.+never awaited\b",
        r"\bevent loop.+(closed|running)\b",
        r"\btask was destroyed\b",
        r"\bnever awaited\b",
        r"\basyncio\.\w+",
        r"\bawait.+outside.+async\b",
        r"\bruntimeerror.+event.?loop\b",
        r"\bnum_workers.+multiprocessing\b",
    ]),

    ("build_module_mismatch", [
        r"\bpybind11\b",
        r"\bcython.+error\b",
        r"\bpyinit_\w+",
        r"\bmultiple definition.+link\b",
        r"\btsconfig\b",
        r"\besm.+cjs\b",
        r"\bcjs.+esm\b",
        r"\bmodule system.+conflict\b",
    ]),

    ("none_undefined_access", [
        r"\b'?nonetype'?.+has no attribute\b",
        r"\battributeerror.+nonetype\b",
        r"\bobject has no attribute\b",
        r"\bnone.+not (subscriptable|callable|iterable)\b",
        r"\breturns?\s+none\b.*\b(attribute|method|call)\b",
    ]),

    ("index_key_error", [
        r"\bindexerror\b",
        r"\bkeyerror\b",
        r"\blist index out of range\b",
        r"\bout of bounds\b",
        r"\bcolumn.+not (found|in)\b",
        r"\bmissing key\b",
        r"\bkey.+not found\b",
    ]),

    ("serialization_parsing_error", [
        r"\bjson(decode|encoder)error\b",
        r"\bjson\.loads?\b.*error\b",
        r"\bserialization.+error\b",
        r"\bdeserializ(e|ation).+fail\b",
        r"\bunicode(decode|encode)error\b",
        r"\bcharmap.+codec\b",
        r"\bto_datetime.+error\b",
        r"\bdate.+pars(e|ing).+fail\b",
        r"\bxml.+pars(e|ing).+error\b",
        r"\byaml.+(load|pars).+error\b",
    ]),

    ("dependency_version_conflict", [
        r"\bversion.+(conflict|mismatch|incompatib)\b",
        r"\bincompatib\w+.+version\b",
        r"\bpip install.+(fail|error)\b",
        r"\bconda.+(conflict|error)\b",
        r"\brequirement.+not satisf\b",
        r"\bshared library.+not found\b",
        r"\bwas not built\b",
        r"\bdocker.+(build|error|fail)\b",
    ]),

    ("type_mismatch", [
        r"\btypeerror\b",
        r"\bunsupported operand\b",
        r"\bshape mismatch\b",
        r"\bcannot convert.+to\b",
        r"\bexpected.+type.+got\b",
        r"\bnot a valid instance\b",
        r"\bdtype.+(mismatch|error|incompatib)\b",
        r"\battributeerror(?!.+nonetype)\b",
        r"\bvalueerror\b",
    ]),

    ("env_config_issue", [
        r"\bpermission denied\b",
        r"\bpermissionerror\b",
        r"\bfilenotfounderror\b",
        r"\bno such file or directory\b",
        r"\baccess denied\b",
        r"\benvironment variable.+(not set|missing)\b",
        r"\bapi key.+(invalid|missing|not)\b",
        r"\bcredential.+(error|invalid|missing)\b",
        r"\bconnection (refused|reset|timeout)\b",
        r"\bsocket.+(error|timeout)\b",
        r"\bsmtp.+error\b",
        r"\bproxy.+error\b",
        r"\b(404|403|401|500).+(error|status)\b",
    ]),
]


def assign_fix_pattern(text: str) -> str:
    text = str(text).lower()

    for label, patterns in PATTERN_RULES:
        for pattern in patterns:
            if re.search(pattern, text):
                return label

    return "other"


def label_patterns() -> pd.DataFrame:
    print(f"Loading filtered posts from: {PYTHON_DEBUG_POSTS_PATH}")
    df = pd.read_csv(PYTHON_DEBUG_POSTS_PATH)

    # Combine title and body into one field for labeling
    df["combined_text"] = (
        df["title"].fillna("") + " " + df["body"].fillna("")
    )

    # Assign labels
    df["fix_pattern"] = df["combined_text"].apply(assign_fix_pattern)

    # Save
    df.to_csv(LABELED_DATA_PATH, index=False)

    print(f"Saved labeled data to: {LABELED_DATA_PATH}")
    print("\nLabel distribution:")
    print(df["fix_pattern"].value_counts())

    return df


if __name__ == "__main__":
    labeled_df = label_patterns()

    print("\nSample labeled rows:")
    print(labeled_df[["question_id", "title", "fix_pattern"]].head(15))
