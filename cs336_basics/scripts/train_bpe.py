import argparse
from typing import List
from cs336_basics.bpe_tokenizer import BpeTokenizer
from cs336_basics.utils import save_vocab_and_merge


class TrainBPE:
    def __init__(self):
        print("Training...")
def parse_args():
    parser = argparse.ArgumentParser(description="Train Tokenizer for Transformer LM")
    parser.add_argument("--experiment_name", type=str, required=True, help="Name for experiment")
    parser.add_argument("--vocab_size", type=int,  help="Vocabulary size")
    parser.add_argument("--input_path", type=str,  help="path of file")
    parser.add_argument("--special_tokens", nargs='+', type = str,  help="special tokens in file")
    parser.add_argument("--output_path", type=str, help="path of output file")
    parser.add_argument("--output_name", type=str, help="name of output file")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if args.experiment_name == "train_bpe":

        print("Training BPE...")
        print(args.special_tokens[0])
        # bpe = Tokenizer(args.input_path, args.vocab_size, args.special_tokens)
        bpe = BpeTokenizer(args.input_path, args.vocab_size, args.special_tokens)
        vocab, merges = bpe.train_bpe()
        save_vocab_and_merge(vocab, merges, args.output_path, args.output_name)
