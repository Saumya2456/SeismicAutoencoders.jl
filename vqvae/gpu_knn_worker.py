#!/usr/bin/env python3
"""GPU worker for the SymVQVAE latent-index rebuild (own process = own CUDA context, so it does not clash with Reactant/XLA).
Protocol (one command per line on stdin, one 'OK ...' line on stdout per command). Data are exchanged as raw files (default /dev/shm).
  X <path> <T> <N>                       training windows, Julia T x N Float32 (column-major)
  KNN <emb> <D> <N> <Mnn> <chunk> <perm> <out_ids> <out_targets>
        emb: Julia D x N Float32, L2-normalised columns; perm: Int64 (1-based) random permutation of 1:N
        -> out_ids: Int32 Mnn x N (1-based neighbour ids), out_targets: Float32 T x N (mean waveform of the Mnn neighbours)
Algorithm = the CPU code: the permutation is cut into chunks of `chunk` windows, every window searches only its own chunk,
self excluded, the Mnn most similar (largest cosine) are kept. A chunk with fewer than Mnn+1 members is filled with the
query itself (what the CPU code ends up with)."""
import sys, numpy as np, torch
dev = "cuda"; X = None
for line in sys.stdin:
    p = line.split()
    if not p: continue
    if p[0] == "X":
        T, N = int(p[2]), int(p[3])
        X = torch.from_numpy(np.fromfile(p[1], dtype=np.float32).reshape(N, T)).to(dev)
        print("OK X", flush=True)
    elif p[0] == "KNN":
        D, N, Mnn, chunk = map(int, p[2:6])
        E = torch.from_numpy(np.fromfile(p[1], dtype=np.float32).reshape(N, D)).to(dev)
        perm = torch.from_numpy(np.fromfile(p[6], dtype=np.int64) - 1).to(dev)
        ids = torch.arange(N, device=dev, dtype=torch.int64).unsqueeze(1).repeat(1, Mnn)    # default: self
        for a in range(0, N, chunk):
            ch = perm[a:a + chunk]; e = E[ch]
            s = e @ e.T; s.fill_diagonal_(float("-inf"))
            k = min(Mnn, len(ch) - 1)
            if k > 0:
                ids[ch, :k] = ch[torch.topk(s, k, dim=1).indices]
        T = X.shape[1]; out = torch.empty(N, T, device=dev)
        for a in range(0, N, 1024):
            out[a:a + 1024] = torch.nn.functional.embedding_bag(ids[a:a + 1024], X, mode="mean")
        (ids + 1).to(torch.int32).cpu().numpy().tofile(p[7])
        out.cpu().numpy().tofile(p[8])
        print("OK KNN", flush=True)
    elif p[0] == "QUIT":
        break
