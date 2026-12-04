"""Transmission of JPEG payloads through a coded BPSK/AWGN link.

Each image's file bytes (no re-compression) are unpacked to bits, split into
``k``-bit information blocks (the last one zero-padded), encoded, sent over
BPSK/AWGN and decoded.  The payload length is treated as error-free side
information (as a protected header would provide), so the receiver knows how
many bits belong to the image.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .channel import awgn, bpsk, bpsk_llr, noise_std
from .ldpc.codes import ChannelCode


@dataclass
class ImageLinkStats:
    payload_bits: int
    bit_errors: int
    blocks: int
    block_errors: int
    channel_uses: int
    mean_iterations: float       # NaN when the decoder does not report iterations
    unconverged_blocks: int      # blocks whose syndrome was never satisfied (-1 if unknown)

    def as_dict(self) -> dict:
        return asdict(self)


def payload_to_blocks(payload: bytes, k: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    n_blocks = -(-bits.size // k)
    padded = np.zeros(n_blocks * k, dtype=np.uint8)
    padded[: bits.size] = bits
    return padded.reshape(n_blocks, k)


def blocks_to_payload(blocks: np.ndarray, n_bytes: int) -> bytes:
    return np.packbits(blocks.reshape(-1)[: 8 * n_bytes]).tobytes()


@torch.no_grad()
def transmit_payloads(payloads: list[bytes], scheme: ChannelCode, ebn0_db: float,
                      max_iter: int, generator: torch.Generator, batch_size: int,
                      device: torch.device) -> tuple[list[bytes], list[ImageLinkStats]]:
    """Send every payload through ``scheme`` at ``ebn0_db``; return received bytes + stats."""
    block_lists = [payload_to_blocks(p, scheme.k) for p in payloads]
    counts = np.array([b.shape[0] for b in block_lists])
    U = torch.from_numpy(np.concatenate(block_lists)).to(device)
    sigma = noise_std(ebn0_db, scheme.rate)

    U_hat = torch.empty_like(U)
    iters = torch.full((U.shape[0],), float("nan"), device=device)
    conv = torch.ones(U.shape[0], dtype=torch.bool, device=device)
    tracks_iterations = True
    for s in range(0, U.shape[0], batch_size):
        u = U[s: s + batch_size]
        x = bpsk(scheme.encode(u))
        res = scheme.decode(bpsk_llr(awgn(x, sigma, generator), sigma), max_iter)
        U_hat[s: s + batch_size] = res.info_bits
        if res.iterations is None:
            tracks_iterations = False
        else:
            iters[s: s + batch_size] = res.iterations.to(iters.dtype)
            conv[s: s + batch_size] = res.converged

    U_hat_np = U_hat.cpu().numpy()
    err_np = (U_hat != U).cpu().numpy()
    iters_np, conv_np = iters.cpu().numpy(), conv.cpu().numpy()

    received, stats = [], []
    start = 0
    for payload, nb in zip(payloads, counts):
        sl = slice(start, start + nb)
        start += nb
        n_bits = 8 * len(payload)
        bit_err = err_np[sl].reshape(-1)[:n_bits]          # padding bits are not payload
        received.append(blocks_to_payload(U_hat_np[sl], len(payload)))
        stats.append(ImageLinkStats(
            payload_bits=n_bits,
            bit_errors=int(bit_err.sum()),
            blocks=int(nb),
            block_errors=int(err_np[sl].any(axis=1).sum()),
            channel_uses=int(nb) * scheme.n,
            mean_iterations=float(iters_np[sl].mean()) if tracks_iterations else float("nan"),
            unconverged_blocks=int((~conv_np[sl]).sum()) if tracks_iterations else -1,
        ))
    return received, stats


def save_payloads(path, payloads: list[bytes]) -> None:
    """Store variable-length payloads as one concatenated buffer + offsets."""
    offsets = np.cumsum([0] + [len(p) for p in payloads]).astype(np.int64)
    data = np.frombuffer(b"".join(payloads), dtype=np.uint8)
    np.savez(path, data=data, offsets=offsets)


def load_payloads(path) -> list[bytes]:
    d = np.load(path)
    data, off = d["data"], d["offsets"]
    return [data[off[i]: off[i + 1]].tobytes() for i in range(off.size - 1)]
