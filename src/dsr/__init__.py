"""Dysarthric speech recognition with a LibriSpeech-100h E-Branchformer.

Three systems are compared on the same held-out test recordings:
  * baseline  - the pretrained E-Branchformer, unchanged
  * finetune  - every parameter further trained on dysarthric speech
  * adapter   - pretrained weights frozen, small bottleneck adapters added to
                each encoder block and trained on the same dysarthric speech
"""

__version__ = "0.1.0"
