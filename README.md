# Bullet-on-TPU

[bullet](https://github.com/jw1912/bullet) with a TPU backend. If you already train your NNUE with bullet, the same
training script runs on a Google TPU:

```sh
cargo run --release --features tpu --example simple
```

The backend compiles the whole training step (forward, backward, AdamW) with XLA and trains on all local TPU chips.
The checkpoints are the same files bullet writes, so your engine and your conversion scripts do not change.

## Branches

| Branch | What |
|---|---|
| `main` | the version optimised for speed, with its own TPU crate, a faster data loader and optional bf16 matrices |
| [`bullet-integration`](https://github.com/tgirolami09/Bullet-on-TPU/tree/bullet-integration) | plain bullet with the TPU as one more backend, next to CUDA, ROCm and Metal |

`bullet-integration` is one commit on top of bullet's `main`, meant to be proposed to bullet. It uses bullet's own training
loop, data loaders and optimisers (RAdam and Ranger included), and always computes f32 matrices at full precision, so it is
slower. Its tests pass on XLA's CPU backend; it has not run on a TPU yet. The rest of this page is about `main`.

## Use it with your script

1. Get a machine with a TPU, Rust 1.87 or later and the `libtpu` Python package. A Kaggle TPU session works.
2. Use this repository instead of bullet. Either put your script in `examples/` here, or change your dependency:

   ```toml
   bullet = { git = "https://github.com/tgirolami09/Bullet-on-TPU", package = "bullet_lib", features = ["tpu"] }
   ```

3. Raise `batch_size` if you can. It must be a multiple of the number of chips (8 on a TPU v5e-8).
   16384 leaves only 2048 positions per chip; Prune's network trains with 131072.

What is supported:

- everything built with `ValueTrainerBuilder`, with the **AdamW** optimiser; RAdam and Ranger are not supported
- every data loader, input type, output bucket type, scheduler and save format
- resuming from a checkpoint, including one written by bullet on a GPU

If your script uses `bullet-trainer` directly instead of `ValueTrainerBuilder`, use the `bullet-tpu` crate the same way.
[`tpu_prune.rs`](examples/advanced/tpu_prune.rs) is the TPU version of [`prune.rs`](examples/advanced/prune.rs).
`track_grad_norms` must stay `false` there: gradient norms are not computed on TPU.

## Options

| Environment variable | Meaning |
|---|---|
| `BULLET_TPU_BF16=1` | one bf16 pass per matrix multiplication: about 20% faster, but rounds more. By default three passes, with errors around 1e-4 |
| `BULLET_PJRT_PLUGIN` | path of the PJRT plugin, if it is not the installed `libtpu` |

## Speed

Measured with `BULLET_TPU_BF16=1` on a Kaggle TPU v5e-8 (8 chips), on Prune's network: 12288 king-bucketed piece-square
inputs plus 64368 pawn-pair and threat inputs, 640 hidden neurons per side, then 16 and 32, with 8 output buckets.

- **5.0 million positions per second**, or 20 s per superbatch of 100 million positions.
- A full training of 600 superbatches (60 billion positions) takes **3 h 30 min** with the 60 GB data file already in
  memory, and 3 h 53 min when it is read from Kaggle's disk for the first time. Both include validation and checkpoints.
- Without `BULLET_TPU_BF16=1`, expect about 4.1 million positions per second (estimated from the time of a step).
- For comparison, one NVIDIA T4 trains the same network at 0.59 million positions per second with bullet's CUDA backend,
  in f32 and with a batch size of 16384.

## Kaggle

`kaggle/job.py` packs this source tree into a Kaggle session, builds it there and runs your commands under a time budget.
It needs the `kaggle` command-line tool, signed in.

```sh
export KAGGLE_USERNAME=you
python3 kaggle/job.py push my-run --accel tpu --dataset you/your-data --budget 28800 \
    --cmd 'cargo run --release --features tpu --example simple; cp -r checkpoints $OUT'
python3 kaggle/job.py status my-run
python3 kaggle/job.py fetch my-run out/
```

Kaggle mounts your dataset under `/kaggle/input`, so the script must read its data from there.

## Tests

```sh
cargo test --workspace
```

Tests that need a device pass without running if there is no PJRT plugin. To run them on a CPU:

```sh
python3 kaggle/fetch_pjrt.py /tmp/pjrt
export BULLET_PJRT_PLUGIN=/tmp/pjrt/cpu/libpjrt_cpu.so
cargo test -p bullet-tpu
cargo test -p bullet_lib --features tpu
```

## Documentation

bullet's own [documentation](docs/0-contents.md) applies unchanged. The GPU backends (`cuda`, `rocm`, `metal`) still work.

## License

[MIT](LICENSE), as bullet. `crates/tpu/src/pjrt_sys.rs` is generated from the PJRT C API header of
[OpenXLA](https://github.com/openxla/xla) and is under the [Apache License 2.0](crates/tpu/LICENSE-APACHE).
