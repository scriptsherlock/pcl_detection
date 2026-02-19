import pandas as pd

file_path = "dontpatronizeme_pcl.tsv"

df = pd.read_csv(
    file_path,
    sep="\t",          # TSV = tab separated
    skiprows=4,        # Skip first 4 lines
    engine="python"
)

print(df.head())
print(df.columns)
