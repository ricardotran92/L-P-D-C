"""LDPC belief-propagation protection of brain-MRI images transmitted over AWGN.

Pipeline: JPEG payload -> (uncoded | LDPC) -> BPSK -> AWGN -> LLR -> decoder
-> JPEG bytes -> fixed EfficientNet-B4 classifier.
"""

__version__ = "1.0.0"
