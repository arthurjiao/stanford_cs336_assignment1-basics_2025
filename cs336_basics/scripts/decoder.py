import torch.cuda

from cs336_basics.softmax import Softmax


def decode(model, tokenizer, prompt: str, max_new_tokens: int = 50, temperature: float = 1.0, upper_p: float = 1.0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ids = tokenizer.encode(prompt)
    ids = torch.tensor(ids)

    model.to(device)
    softmax = Softmax(-1, device)
    with torch.no_grad:
        model.eval()
        for _ in range(max_new_tokens):
            logits = model(ids)
            logits = logits[:,-1,:]
            logits /= temperature
            prob = softmax.forward(logits)
            sorted_prob, sorted_ind = torch.sort(prob, dim = -1, descending=True)
            accumulate_prob = torch.cumsum(sorted_prob, dim= -1)
            cutoff= accumulate_prob> upper_p
            cutoff[...,1:] = cutoff[...,:-1]
            cutoff[...,0] = False
            sorted_prob[cutoff] = 0
            sorted_prob /= torch.sum(sorted_prob, dim = -1, keepdim=True)
            next_id = torch.multinomial(sorted_prob, num_samples=1)
            next_id = sorted_ind.gather( -1,next_id)
            ids = torch.concat([ids, next_id], dim = -1)
            if tokenizer.encode('<|endoftext|>')[0] == next_id.item() :
                break

    return tokenizer.decode(ids[0].tolist())
