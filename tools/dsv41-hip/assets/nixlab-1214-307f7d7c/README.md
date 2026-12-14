# Pinned file manifests for DeepSeek-V4.1-Flash-1214

- `checkpoint_files.json`: every file of nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw at 307f7d7c14d2973adad44f476dbf84d3acca9b91
  (2026-12-14; that commit changed only README.md and config.json against 3eb9aeb1, the weights are 3eb9aeb1's).
- `original_files.json`: every file of deepseek-ai/DeepSeek-V4.1-Flash-1214 at 1589ebaad349c28fa53ee02584ff0b48c1728522
  (prepare/verify authenticate only the Engram shards 47/48 from it).

Both written from the Hub's blob metadata (`HfApi().model_info(repo, revision, files_metadata=True)`): an LFS file is
pinned by its sha256, a git file by its blob sha1, in the schema of `assets/checkpoint_files.json`. Used through
`locks/nixlab-1214-307f7d7c.json` (`TFP_INPUT_LOCK` for prepare_inputs.sh / verify_inputs.sh, `--lock` for the Python tools).
