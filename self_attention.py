import torch
import torch.nn.functional as F

def attention(x,w_q,w_k,w_v, causal_mask = True):
    q,k,v = x @ w_q, x @ w_k, x @ w_v

    att = q @ k.T
    att = att / torch.sqrt(torch.tensor(w_q.shape[1]))

    if causal_mask:
        seq_len = att.shape[0]
        mask = torch.triu((torch.ones(seq_len,seq_len)), diagonal = 1)
        att = torch.where(mask == 1, -torch.inf, att)

    att_soft = F.softmax(att, dim = 1)
    output = att_soft @ v
    return output

if __name__ == "__main__":

    X = torch.randn(3, 4)  
    W_Q = torch.randn(4, 2)
    W_K = torch.randn(4, 2)
    W_V = torch.randn(4, 2)

    output = attention(X, W_Q, W_K, W_V)
    print(output)
    print(output.shape)  