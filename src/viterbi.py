import torch

def viterbi_align(emissions, tokens):
    emissions = emissions[0]  # remove batch → (T, V)
    T, V = emissions.shape
    N = len(tokens)

    # DP matrix
    dp = torch.full((T, N), float('-inf'))
    backpointer = torch.zeros((T, N), dtype=torch.long)

    # Initialization
    dp[0, 0] = emissions[0, tokens[0]]

    # Fill DP
    for t in range(1, T):
        for j in range(N):
            stay = dp[t-1, j]

            move = dp[t-1, j-1] if j > 0 else float('-inf')

            if move > stay:
                dp[t, j] = move + emissions[t, tokens[j]]
                backpointer[t, j] = j-1
            else:
                dp[t, j] = stay + emissions[t, tokens[j]]
                backpointer[t, j] = j

    # Backtrack
    path = []
    j = N - 1
    for t in reversed(range(T)):
        path.append(j)
        j = backpointer[t, j].item()

    path.reverse()
    return path