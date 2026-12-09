"""Cosine similarity between our refusal direction and the authors' one for the same model.

    python scripts/compare_direction.py runs/yi-6b-chat/direction.pt reference_results/yi-6b-chat_direction.pt

Writes direction_comparison.json next to our direction.
"""
import json
import os
import sys

import torch

ours_path, theirs_path = sys.argv[1], sys.argv[2]
ours = torch.load(ours_path, map_location='cpu').double()
theirs = torch.load(theirs_path, map_location='cpu').double()
result = {
    'cosine_similarity': torch.nn.functional.cosine_similarity(ours, theirs, dim=0).item(),
    'norm_ours': ours.norm().item(),
    'norm_authors': theirs.norm().item(),
    'authors_file': os.path.basename(theirs_path),
}
with open(os.path.join(os.path.dirname(ours_path), 'direction_comparison.json'), 'w') as f:
    json.dump(result, f, indent=4)
# direction.pt is saved by the pipeline as a view of the whole candidate tensor, so the file
# holds every candidate (MBs). Keep a compact copy of the selected vector for the repository.
torch.save(ours.float().clone(), os.path.join(os.path.dirname(ours_path), 'direction_compact.pt'))
print(result)
