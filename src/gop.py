import torch

def compute_gop(emissions, path, tokens):
    emissions = emissions[0]  # (T, V)

    token_scores = {i: [] for i in range(len(tokens))}

    for t, token_idx in enumerate(path):
        correct_token = tokens[token_idx]

        score = emissions[t, correct_token]  # log prob directly
        token_scores[token_idx].append(score.item())

    # average score per token
    avg_scores = []
    for i in range(len(tokens)):
        if token_scores[i]:
            avg_scores.append(sum(token_scores[i]) / len(token_scores[i]))
        else:
            avg_scores.append(float('-inf'))

    return avg_scores



