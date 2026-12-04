import numpy as np
import pytest
import torch

from ldpc_mri.channel import awgn, biawgn_shannon_limit_db, bpsk, bpsk_llr, noise_std
from ldpc_mri.config import CodeConfig
from ldpc_mri.ldpc.bp_decoder import BPDecoder
from ldpc_mri.ldpc.construction import gallager_parity_check, has_4cycle, systematic_encoder

# (20, 15) example of the lecture (Sklar Eq. 8.86, Fig. 8.12), 1-indexed bits.
LECTURE_CHECKS = [[1, 2, 3, 7, 9, 14, 16, 18], [4, 5, 6, 8, 12, 18, 19, 20],
                  [1, 4, 7, 8, 11, 13, 15, 19], [2, 5, 9, 10, 11, 12, 16, 17],
                  [3, 6, 10, 13, 14, 15, 17, 20]]


@pytest.fixture(scope="module")
def small_code():
    return systematic_encoder(gallager_parity_check(CodeConfig(n=240, dv=3, dc=6, seed=1)))


def test_gallager_is_regular_and_4cycle_free(small_code):
    H = small_code.H
    assert set(H.sum(axis=0)) == {3} and set(H.sum(axis=1)) == {6}
    assert not has_4cycle(H)


def test_lecture_example_rank_deficiency():
    H = np.zeros((5, 20), dtype=np.uint8)
    for m, bits in enumerate(LECTURE_CHECKS):
        H[m, np.array(bits) - 1] = 1
    code = systematic_encoder(H)
    # Every column has weight 2, so the five rows sum to zero: rank 4, k = 16.
    assert code.k == 16
    u = np.random.default_rng(0).integers(0, 2, (32, code.k))
    assert not code.syndrome(code.encode(u)).any()


def test_encoder_gives_codewords(small_code):
    u = np.random.default_rng(1).integers(0, 2, (64, small_code.k))
    c = small_code.encode(u)
    assert not small_code.syndrome(c).any()
    np.testing.assert_array_equal(c[:, small_code.info_idx], u)


@pytest.mark.parametrize("algorithm", ["spa", "nms"])
def test_decoder_noiseless_and_noisy(small_code, algorithm):
    dec = BPDecoder(small_code.H, algorithm=algorithm)
    gen = torch.Generator().manual_seed(0)
    u = np.random.default_rng(2).integers(0, 2, (200, small_code.k))
    c = torch.as_tensor(small_code.encode(u))
    # Noiseless: channel hard decision already satisfies all checks -> 0 iterations.
    out = dec.decode(bpsk(c) * 10.0, max_iter=20)
    assert torch.equal(out.codeword, c) and int(out.iterations.max()) == 0
    # High SNR: decoding must remove every channel error.
    sigma = noise_std(6.0, small_code.rate)   # n=240 still fails occasionally at 4 dB
    out = dec.decode(bpsk_llr(awgn(bpsk(c), sigma, gen), sigma), max_iter=50)
    assert torch.equal(out.codeword, c) and bool(out.converged.all())


def test_decoder_corrects_a_flipped_bit(small_code):
    dec = BPDecoder(small_code.H, algorithm="spa")
    c = torch.zeros(1, small_code.n, dtype=torch.uint8)
    llr = torch.full((1, small_code.n), 2.0)
    llr[0, 17] = -1.0                      # one unreliable wrong bit
    out = dec.decode(llr, max_iter=10)
    assert torch.equal(out.codeword, c) and int(out.iterations[0]) >= 1


def test_shannon_limit_rate_half():
    # Binary-input AWGN limit at R = 1/2 is about 0.187 dB (lecture notebook 8.2.1).
    assert abs(biawgn_shannon_limit_db(0.5) - 0.187) < 0.01
