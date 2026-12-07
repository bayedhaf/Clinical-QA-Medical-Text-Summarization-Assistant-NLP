from datasets import load_dataset

base = "hf://datasets/csebuetnlp/xlsum@refs%2Fconvert%2Fparquet/amharic"
xl = load_dataset("parquet", data_files={
    "train":      f"{base}/train/*.parquet",
    "validation": f"{base}/validation/*.parquet",
    "test":       f"{base}/test/*.parquet",
})

print(xl)
print(xl["train"][0].keys())      # expect: id, url, title, summary, text

for split in xl:
    xl[split].to_json(f"xlsum_{split}.jsonl", force_ascii=False)
print("saved xlsum_train.jsonl, xlsum_validation.jsonl, xlsum_test.jsonl")