"""Beam constraints for the offset, fixed-length SIDs used by Beauty."""
import numpy as np
import torch
from transformers import LogitsProcessor


class PrefixLogitsProcessor(LogitsProcessor):
    """Compile the allowed catalog once. Row 0 is an unreachable prefix.

    Reconstruct each beam's node from its current suffix, so beam reordering,
    repeated parents and a shorter final batch require no mutable state.
    """

    def __init__(self, num_codebooks, codebook_size, train_mapping, num_beams, device):
        self.depth = num_codebooks
        self.width = codebook_size
        codes = np.asarray(list(train_mapping.values()))
        if (codes.ndim != 2 or codes.shape[1] != self.depth
                or not np.issubdtype(codes.dtype, np.integer)):
            raise ValueError("Expected a nonempty catalog of fixed-length integer SIDs")
        local = codes - np.arange(self.depth) * self.width
        if np.any((local < 0) | (local >= self.width)):
            raise ValueError("SID token outside its position's codebook")

        self.blocked = []
        self.edges = []
        parents = np.ones(len(codes), dtype=np.int64)
        for pos, tokens in enumerate(local.T):
            rows = int(parents.max()) + 1
            blocked = np.ones((rows, self.width), dtype=bool)
            blocked[parents, tokens] = False
            self.blocked.append(torch.from_numpy(blocked).to(device))
            if pos + 1 < self.depth:
                # A child is uniquely identified by its parent and next token.
                _, inverse = np.unique(parents * self.width + tokens, return_inverse=True)
                children = inverse + 1
                # Two unused columns map out-of-range tokens to the dead row.
                edges = np.zeros((rows, self.width + 2), dtype=np.int32)
                edges[parents, tokens + 1] = children
                self.edges.append(torch.from_numpy(edges).to(device))
                parents = children

    def __call__(self, input_ids, scores):
        # The prompt has one user token followed by whole SIDs.
        depth = (input_ids.shape[1] - 1) % self.depth
        if depth == 0:
            blocked = self.blocked[0][1]
        else:
            node = torch.ones_like(input_ids[:, 0], dtype=torch.long)
            for pos in range(depth):
                column = input_ids[:, pos - depth] - pos * self.width + 1
                column = column.clamp_(0, self.width + 1)
                node = self.edges[pos][node, column].long()
            blocked = self.blocked[depth].index_select(0, node)

        start = depth * self.width
        end = start + self.width
        scores[:, :start].fill_(-torch.inf)
        scores[:, start:end].masked_fill_(blocked, -torch.inf)
        scores[:, end:].fill_(-torch.inf)
        return scores
