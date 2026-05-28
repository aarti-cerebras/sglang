# Attention Backend Unit Tests

Module-level correctness tests for every SGLang attention backend, covering
every supported `(attention method × backend × forward mode × runner mode ×
input shape × speculative kind × cache layout)` combination. Each test
exercises one isolated case and compares against an **independent
PyTorch reference**.

This is the unit-level counterpart to the server-level tests under
`test/registered/attention/test_*.py`. A failure here pinpoints the exact
backend method and input shape that broke; the server-level tests verify
end-to-end correctness but don't isolate which combination regressed.

## Quick start

```bash
# Run the full suite
python -m unittest discover -s test/registered/attention/unittest -p 'test_*.py'

# Run one backend × method
python test/registered/attention/unittest/mla/test_triton.py -v

# Run one test method
python test/registered/attention/unittest/dense/test_triton.py \
  TestTritonDenseAttentionBackendCorrectness.test_layout_robustness_cases -v
```

A test fail that **isn't** documented in `KNOWN_FAILURES.md` should be
treated as a regression.

## Layout

```
test/registered/attention/unittest/
├── README.md                          (this file)
├── KNOWN_FAILURES.md                  (every documented production-side limitation)
├── common/
│   ├── attention_methods/             (one fixture file per attention method)
│   └── runner_modes/                  (CUDA-graph, split-op, speculative orchestrators)
└── <method>/                          (dense, swa, mla, gdn, kda, lightning,
    ├── README.md                       mamba, dsa, dsv4, dual_chunk)
    └── test_<backend>.py
```

Each per-method `README.md` lists the coverage matrix and any production-
unsupported combinations for that attention family.
