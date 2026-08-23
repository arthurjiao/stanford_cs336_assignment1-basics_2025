import argparse
import os.path
from argparse import Namespace

import numpy as np
import torch

from cs336_basics.adamw import AdamW
from cs336_basics.bpe_tokenizer import BpeTokenizer
from cs336_basics.cross_entropy import CrossEntropy
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.utils import load_checkpoint, lr_schedule, get_batch, save_checkpoint, grad_clip, load_vocab_and_merge
from tests.conftest import vocab_size
from tqdm import tqdm, trange

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = args.vocab_size
    context_length = args.context_length
    d_model = args.d_model
    num_layers = args.num_layers
    num_heads = args.num_heads
    d_ff= args.d_ff
    rope_theta = args.theta
    lr = args.lr
    eps = args.eps
    beta1 = args.beta1
    beta2 = args.beta2
    weight_decay = args.weight_decay
    total_iters = args.total_iters
    batch_size = args.batch_size
    min_learning_rate = args.min_lr
    warmup_iters = args.warmup_iters
    ckpt_interval = args.ckpt_interval
    start_iter = 0
    train_data = np.load(args.train_data_path,mmap_mode='r')
    val_data = np.load(args.val_data_path, mmap_mode='r')


    model = TransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, device, None)
    optimizer = AdamW(params=model.parameters(), lr=lr, eps= eps, betas=(beta1, beta2), weight_decay = weight_decay)
    if args.checkpoint_path and os.path.exists(args.checkpoint_parth):
        start_iter = load_checkpoint(args.checkpoint_path, model, optimizer)
    progress = trange(0, total_iters)
    ce= CrossEntropy()
    for iter in progress:
        if iter < start_iter:
            continue
        lr = lr_schedule(iter, args.lr,min_learning_rate,warmup_iters,total_iters)
        for param in optimizer.param_groups:
            param['lr'] = lr
        model.train()
        x, y = get_batch(train_data, batch_size, context_length, device)
        logits = model.forward(x)
        loss=ce.forward( logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        grad_clip(model.parameters(), args.max_grad_norm)
        optimizer.step()
        if iter % args.log_interval == 0:
            tqdm.write(f"[Eval @ Iter {iter}] loss {loss.item():.4f}")
        if iter %     args.eval_interval == 0:

            model.eval()
            with torch.no_grad():
                x,y = get_batch(val_data,  batch_size, context_length, device)
                val_logits=model.forward(x)
                val_loss = ce.forward(val_logits.view(-1, logits.size(-1)), y.view(-1))
                tqdm.write(f"[Eval @ Iter {iter}] Val loss {val_loss.item():.4f}")

        if iter %     ckpt_interval == 0:
            save_checkpoint( model,optimizer,iter,args.checkpoint_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data_path', type=str, required=True)
    parser.add_argument('--val_data_path', type=str, required=True)
    parser.add_argument('--checkpoint_path', type=str, default="data/checkpoint.pt")

    parser.add_argument('--vocab_size', type=int, required=True)
    parser.add_argument('--context_length', type=int, default=32)

    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=2048)
    parser.add_argument('--theta', type=float, default=None)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_iters', type=int, default=200)
    parser.add_argument('--total_iters', type=int, default=5000)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--eval_interval', type=int, default=200)
    parser.add_argument('--ckpt_interval', type=int, default=500)

    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.99)

    args = parser.parse_args()

    vocab, merges = load_vocab_and_merge("data/tinystory_train_token_data.pt")
    tokenizer = Tokenizer(vocab, merges, ['<|endoftext|>'])
    with open("data/TinyStories-train.txt", "wr") as f:
        train_data = [tokenizer.encode(l) for l in f.readlines()]
    with open(args.val_data_path, "r") as f:
        valid_data = [tokenizer.encode(l) for l in f.readlines()]

    train(args)