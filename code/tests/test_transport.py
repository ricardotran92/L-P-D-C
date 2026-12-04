import numpy as np
import torch

from ldpc_mri.config import CodeConfig, DecoderConfig
from ldpc_mri.experiments import Condition
from ldpc_mri.ldpc.codes import GallagerBP, Uncoded
from ldpc_mri.ldpc.construction import gallager_parity_check, systematic_encoder
from ldpc_mri.metrics import task_metrics
from ldpc_mri.transport import (blocks_to_payload, load_payloads, payload_to_blocks,
                                save_payloads, transmit_payloads)


class _Cfg:  # minimal stand-in for Config used by GallagerBP
    decoder = DecoderConfig()


def test_payload_roundtrip():
    payload = bytes(range(256)) * 3 + b"\x01"
    blocks = payload_to_blocks(payload, 100)
    assert blocks.shape == (-(-len(payload) * 8 // 100), 100)
    assert blocks_to_payload(blocks, len(payload)) == payload


def test_save_load_payloads(tmp_path):
    payloads = [b"", b"abc", bytes(1000)]
    save_payloads(tmp_path / "x.npz", payloads)
    assert load_payloads(tmp_path / "x.npz") == payloads


def test_transmit_high_snr_is_error_free():
    code = systematic_encoder(gallager_parity_check(CodeConfig(n=240, dv=3, dc=6, seed=1)))
    payloads = [np.random.default_rng(i).bytes(300 + 37 * i) for i in range(3)]
    for scheme, db in [(GallagerBP(code, "spa", _Cfg, torch.device("cpu")), 5.0),
                       (Uncoded(240), 12.0)]:
        rx, stats = transmit_payloads(payloads, scheme, db, 30, torch.Generator().manual_seed(0),
                                      batch_size=16, device=torch.device("cpu"))
        assert rx == payloads
        assert all(s.bit_errors == 0 and s.channel_uses == s.blocks * scheme.n for s in stats)


def test_condition_names_are_unique_and_sortable():
    a = Condition("ldpc", "spa", 50, 1.25)
    b = Condition("uncoded", None, 0, -1.0)
    assert a.name == "ldpc-spa-I50_+01.25dB" and b.name == "uncoded_-01.00dB"


def test_undecodable_counts_as_error():
    m = task_metrics(np.array([0, 1, 2, 3]), np.array([0, 1, -1, 3]), 4)
    assert m["accuracy"] == 0.75 and m["decodable_rate"] == 0.75 and m["macro_f1"] < 1.0
