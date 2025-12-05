# Data

`tinyshakespeare.txt` is the 1,115,394-byte Tiny Shakespeare corpus from
Karpathy's `char-rnn` repository. The text is public domain. It is vendored
here (1.1 MB) so that every experiment in this repository is reproducible
without network access. Check `sha256.txt` before trusting a fresh copy.

No other data is downloaded or used: all other tasks are generated
procedurally from a seeded `torch.Generator`.
