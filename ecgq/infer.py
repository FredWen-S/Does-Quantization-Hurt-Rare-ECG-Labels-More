import torch

from ecgq.data import windows


@torch.no_grad()
def predict(model, x, device="cpu", bs=512):
    """Window-max sigmoid scores for full 10 s records x: (N, 12, T) -> (N, n_labels) numpy."""
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        w, n = windows(x[i:i + bs].to(device, non_blocking=True))
        logits = model(w).float()
        out.append(torch.sigmoid(logits.view(-1, n, logits.shape[-1])).amax(dim=1).cpu())
    return torch.cat(out).numpy()
