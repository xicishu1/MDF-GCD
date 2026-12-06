# MDF-GCD

MDF-GCD (Multi-Domain Fine-grained Generalized Category Discovery) is a framework for radio-frequency fingerprint identification in open electromagnetic environments. It jointly recognizes known emitters and discovers unknown emitter categories.

The method combines an RF-oriented feature extractor and signal-aware augmentation with two training components: multi-domain nearest-neighbor alignment and fine-grained pattern perception. Power, squared, and cubed spectra provide complementary physical priors for more reliable neighbor mining, while the fine-grained branch captures subtle hardware-induced differences. Only the main branch is retained during inference, so the auxiliary training design does not add inference-time overhead.
