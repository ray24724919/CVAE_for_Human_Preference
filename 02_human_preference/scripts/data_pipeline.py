import argparse
from datasets import load_dataset
import numpy as np
import tqdm
import os


def mode_nlp(args):
    from transformers import T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained("t5-base")

    data_size = len(args.dataset["train"]["question"])
    x, y1_y2, score = [], [], []

    def seq_padding(seqs, pad_token):
        pad_length = max(len(seq) for seq in seqs)
        return [seq + [pad_token] * (pad_length - len(seq)) for seq in seqs], pad_length

    for i in tqdm.tqdm(range(data_size)):
        x.append(tokenizer.encode(args.dataset["train"]["question"][i]["full_text"]))
        y1_y2.append(tokenizer.encode(args.dataset["train"]["answer_0"][i]))
        y1_y2.append(tokenizer.encode(args.dataset["train"]["answer_1"][i]))
        score.append(args.dataset["train"]["score_0"][i])

    x, x_len = seq_padding(x, 0)
    y1_y2, y_len = seq_padding(y1_y2, 0)
    length = np.array([x_len, y_len])

    np.savetxt(os.path.join(args.out_dir, "x.csv"), np.array(x))
    np.savetxt(os.path.join(args.out_dir, "y1_y2.csv"), np.array(y1_y2))
    np.savetxt(os.path.join(args.out_dir, "score.csv"), np.array(score))
    np.savetxt(os.path.join(args.out_dir, "length.csv"), length)


def mode_sbert(args):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    data_size = len(args.dataset["train"]["question"])
    x, y1, y2, score = [], [], [], []

    for i in tqdm.tqdm(range(data_size)):
        x.append(args.dataset["train"]["question"][i]["full_text"])
        y1.append(args.dataset["train"]["answer_0"][i])
        y2.append(args.dataset["train"]["answer_1"][i])
        score.append(args.dataset["train"]["score_0"][i])

    x = model.encode(x)
    y1 = model.encode(y1)
    y2 = model.encode(y2)

    out = args.out_dir
    np.savetxt(os.path.join(out, "x_new3.csv"), x)
    np.savetxt(os.path.join(out, "y1_new3.csv"), y1)
    np.savetxt(os.path.join(out, "y2_new3.csv"), y2)
    np.savetxt(os.path.join(out, "score_new3.csv"), np.array(score))


def mode_text(args):
    import pandas as pd

    data_size = len(args.dataset["train"]["question"])
    data = {"question": [], "answer_0": [], "answer_1": [], "score_0": []}

    for i in tqdm.tqdm(range(data_size)):
        data["question"].append(args.dataset["train"]["question"][i]["full_text"])
        data["answer_0"].append(args.dataset["train"]["answer_0"][i])
        data["answer_1"].append(args.dataset["train"]["answer_1"][i])
        data["score_0"].append(args.dataset["train"]["score_0"][i])

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(args.out_dir, "dataset.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description="WebGPT data preprocessing pipeline")
    parser.add_argument("mode", choices=["nlp", "sbert", "text"], help="Processing mode")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()

    args.dataset = load_dataset("openai/webgpt_comparisons", cache_dir=args.cache_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    globals()[f"mode_{args.mode}"](args)


if __name__ == "__main__":
    main()
