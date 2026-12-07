"""Train a custom Amharic BPE tokenizer (Hugging Face `tokenizers`).
Only TRAIN splits are used, so the test sets stay unseen."""
import os, json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLEAN = os.path.join(ROOT, "data", "clean")
OUT_DIR = os.path.join(ROOT, "tokenizer")
VOCAB_SIZE = 16000
os.makedirs(OUT_DIR, exist_ok=True)

def lines():
    with open(os.path.join(CLEAN, "clean_sentences.txt"), encoding="utf-8") as f:
        for l in f:
            yield l.strip()
    with open(os.path.join(CLEAN, "clean_amharic.jsonl"), encoding="utf-8") as f:
        for l in f:
            for p in json.loads(l)["text"].splitlines():
                yield p
    for name, keys in [("sum_train.jsonl", ("text", "summary")), ("qa_train.jsonl", ("question", "answer"))]:
        with open(os.path.join(CLEAN, name), encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                for k in keys:
                    for p in r[k].splitlines():
                        yield p

tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation()])
tok.decoder = decoders.Metaspace()
trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2,
                              special_tokens=["<pad>", "</s>", "<unk>"], show_progress=True)
tok.train_from_iterator((l for l in lines() if l), trainer)
path = os.path.join(OUT_DIR, "amharic_bpe.json")
tok.save(path)
print("vocab size:", tok.get_vocab_size(), "| saved:", path)
sample = "ኢትዮጵያ የማርበርግ ቫይረስን በመቆጣጠር ያደረገችው ጥረት ስኬታማ ነው።"
enc = tok.encode(sample)
print(enc.tokens); print(tok.decode(enc.ids))