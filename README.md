# PHS-Benchmark

A benchmark for identifying port-Hamiltonian systems from data. Write a training script, run it on
your computer against three simulated systems, and compare its scores with other methods.

- **Systems:** mass-spring-damper, pendulum, RLC circuit.
- **Tracks:** input-output (`io`, the states are hidden) and input-state-output (`ios`).
- **Leaderboard:** <https://mlinaresv.github.io/PHSID-Benchmark/>

## Install

You need Python 3.10 or newer. A virtual environment is recommended.

```bash
pip install phs-benchmark
```

Or the current version from GitHub:

```bash
pip install git+https://github.com/mlinaresv/PHSID-Benchmark
```

On Linux, pip downloads PyTorch with GPU support, which takes several GB. For the much smaller CPU
version, run this first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quick start

```bash
phs-benchmark data                # generate the datasets (a few minutes, about 100 MB)
phs-benchmark examples examples   # copy the example methods to ./examples
phs-benchmark serve               # start the app
```

Open <http://localhost:6006>, choose `examples/train.py` and `examples/hparams.yaml`, a system and a
track, and press **Run training**. The scores appear under **Results**, which
lists only the runs made on your computer. The online leaderboard is separate: it shows what users chose
to submit.

> **Submitted scripts run as normal Python code with your permissions.** Only run scripts that you
> trust. The app only accepts connections from your own computer.

Datasets, trained models and results are stored in `~/.phs-benchmark`. Set `PHS_HOME` to use another
folder, or `PHS_DATA_DIR` to move only the datasets.

## Write your own method

Your script defines `train()` and returns a PyTorch module:

```python
def train(train_data, hparams, track, report):
    ...
    report(loss, step, total_steps, learning_rate)  # after every optimizer step, optional
    return model
```

`train_data[i]` is one trajectory: a dictionary with `inputs`, `outputs`, `time` and, on the `ios`
track, `trajectory` (the states). `hparams` is your YAML file as a dictionary.

### Show the training progress with `report`

`report` is a function that the app gives to `train()`. Call it once after every optimizer step to see the
percentage completed and the loss curve live. The app also saves the values, and the **View** button in the
**Training** column of the results plots them later.

| Argument | Meaning |
|---|---|
| `loss` | training loss of the step: a number, or a tensor with one value. NaN and infinity leave a gap in the curve |
| `step` | steps done so far, counted from 1. A value of 0 stops the training with an error |
| `total_steps` | steps of the whole training, for the percentage |
| `learning_rate` | optional: the rate used in the step |

```python
for step in range(1, total_steps + 1):
    ...
    optimizer.step()
    report(loss.item(), step, total_steps, optimizer.param_groups[0]["lr"])
    # scheduler.step() goes after report, so that the reported rate is the one used
```

For trainings with millions of steps, call it less often, such as once per epoch, with `step` still
counting optimizer steps: the app keeps every value in memory.

`report` does not affect the training or the scores. You can leave it out of the signature of `train()`,
and then the app shows no progress. To also run your script outside the app, declare it as `report=None`
and check it before each call.

### What the model provides

| The model provides | Shape | Needed for |
|---|---|---|
| `model(x, u)`: the next state | `(B, n), (B, m) -> (B, n)` | everything |
| `model.output(x, u)`, or `model.G(x)` | `(B, p)`, or `(B, n, p)` | output, passivity and power metrics |
| `model.hamiltonian(x)` | `(B,)` | passivity, power and Hamiltonian metrics |
| `model.R(x)` | `(B, n, n)` | passivity and power metrics |
| `model.initial_state(u, y)` | `(B, 100, m), (B, 100, p) -> (B, n)` | a good start on the `io` track |

Start the script with a line such as `"""My-Method submission: what it does.` The results table shows that
name in capitals; without it, it shows the ID of the run.

In the same docstring you can add a short summary, up to the next blank line. The **View** button in the
**Summary** column shows it, in the app and on the online leaderboard. Without it, the button shows the whole
docstring. Any labels work, for example:

```python
"""My-Method submission: a neural network with a port-Hamiltonian structure.

Summary:
    Model:    dx/dt = (J - R) grad H(x) + G u,  y = G^T grad H(x)
    Learns:   constant matrices J, R and G, and H as a network
    Data:     all samples; derivatives by finite differences
    Loss:     error of the derivatives and of the outputs
    Training: Adam with a cosine learning rate
"""
```

Define the model class in the same file, since it is loaded again from there. `examples/train.py` is a
short complete method. `examples/iso-phnn`, `examples/phnn-sindy-kan` and `examples/gp-phs` are larger
ones for the `ios` track. The last two need `pip install "phs-benchmark[kan]"` and
`pip install "phs-benchmark[gp]"`.

## Metrics

Lower is better for all of them.

| Metric | Track | Meaning |
|---|---|---|
| `sim_rmse` | both | error of the simulated output |
| `passivity_violation` | both | energy produced from nothing, starting at rest |
| `power_balance_residual` | both | mismatch between stored, supplied and dissipated power |
| `state_rmse` | `ios` | error of the simulated states |
| `hamiltonian_error` | `ios` | error of the energy function, ignoring a constant |

The exact definitions are in `benchmark_platform/test/evaluator.py`.

## Submit to the leaderboard

Press **Export** next to a run and follow [CONTRIBUTING.md](CONTRIBUTING.md).

## Development

```bash
git clone https://github.com/mlinaresv/PHSID-Benchmark && cd PHSID-Benchmark
pip install -e ".[dev,kan,gp]"
python -m pytest
python scripts/smoke_test.py   # installs and uses the package as a new user would
```

`phgen` is the data generator. The benchmark datasets are defined in `phgen/configs`.

## Licence

MIT, see [LICENSE](LICENSE).
