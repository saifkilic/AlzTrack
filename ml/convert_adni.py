import pandas as pd

OUT_DIR = r"D:\FYP\alztrack\ml\data\raw\adni"

VOLUME_COLS = [
    "ST29SV", "ST88SV",
    "ST37SV", "ST96SV",
    "ST24CV", "ST83CV",
    "ST10CV",
    "ST19SV", "ST78SV", "ST20SV", "ST79SV",
]


df = pd.read_csv(f"{OUT_DIR}/ADNIMERGE_lite.csv")
for col in ["ST19SV", "ST78SV", "ST20SV", "ST79SV"]:
    print(col, "non-null count:", df[col].notna().sum(), "/", len(df))


for t in ["UCSFFSX", "UCSFFSX51", "UCSFFSX6", "UCSFFSX7"]:
    df = pd.read_csv(f"{OUT_DIR}/{t}.csv")
    present = [c for c in ["ST19SV", "ST78SV", "ST20SV", "ST79SV"] if c in df.columns]
    print(t, "-> has:", present, "  rows:", len(df))