from datasets import load_dataset
import os

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-103-raw-v1"
)

os.makedirs("data/raw/wikitext-103", exist_ok=True)

for split in ["train", "validation", "test"]:
    name = "val" if split == "validation" else split

    with open(
        f"data/raw/wikitext-103/{name}.raw.txt",
        "w",
        encoding="utf-8"
    ) as f:
        for row in dataset[split]:
            text = row["text"].strip()
            if text:
                f.write(text + "\n")

print("Dataset downloaded and saved successfully!")
print("Files created in data/raw/wikitext-103/")
