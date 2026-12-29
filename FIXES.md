# Fixes

Each problem was confirmed on 2026-12-23 by reading the code and, where noted, by running it.
Ticked items were fixed on 2026-12-23 (4.1 on 2026-12-24; 3.1, 3.7 and 4.2 on 2026-12-29); the rest are open. File paths are those of the review: `config/` is now `phgen/configs/` and `examples/` is `benchmark_platform/examples/`. At the time of the review, Flask and pytest were not installed, so web app items were confirmed from the code only.

Effort: **small** = a local edit; **medium** = several files or a new test; **large** = a design decision plus changes across the project.

## 1. Blocks running the project

- [x] **1.2 Generated data does not land where the app looks**
  - Files: `config/*.yaml`, `scripts/generate_dataset.py`, `benchmark_platform/app.py`, `examples/plot_trajectories.py`
  - Why: configs write one file to `/data/` at the filesystem root, which does not exist here and normally needs root access to create. The app needs `data/<system>/train/data.h5` and `test/data.h5`, and nothing creates that split.
  - Effort: medium
  - Check: from a fresh clone, the documented commands create both files for all three systems, and the app finds them.

- [x] **1.3 Models that use autograd inside `forward` or `output` crash in evaluation**
  - Files: `benchmark_platform/test/evaluator.py` (`_rollout`, `_output`)
  - Why: both run under `torch.no_grad()`. Port-Hamiltonian networks often compute the gradient of H with autograd. A model doing so in `forward` failed with a `RuntimeError`.
  - Effort: small
  - Check: a test model calling `torch.autograd.grad` in `forward` and `output` evaluates, and memory does not grow with rollout length.

- [x] **1.4 The IO track crashes when the latent size differs from the physical state size**
  - Files: `benchmark_platform/test/evaluator.py` (`evaluate_model`)
  - Why: state RMSE is computed on both tracks, though documented as IOS only. A 4-state latent model failed with a shape error. When sizes match, the value compares unrelated coordinates.
  - Effort: small
  - Check: a 4-state latent model finishes on IO, with `state_rmse` reported as null.

## 2. Can give wrong benchmark results

- [x] **2.1 Physical parameters change per trajectory, but the model is not given them**
  - Files: `config/*.yaml`, `phgen/generate.py`, `benchmark_platform/test/evaluator.py`
  - Why: the model is called as `model(x, u)`, so one model must fit many different systems. The true model of one mass-spring trajectory scored 0.65 state RMSE over the test set, against 0.001 on its own trajectory.
  - Effort: large. Decide first: fixed parameters per dataset, or parameters passed to the model.
  - Decision: fixed parameters per dataset.
  - Check: a model with the true physics scores close to zero over the whole test set.

- [x] **2.2 The IO track starts from a state unrelated to the trajectory**
  - Files: `benchmark_platform/test/evaluator.py` (`_initial_state`), `benchmark_platform/train/runner.py`
  - Why: the model gets only a batch size to choose its initial state, zero by default, while trajectories start elsewhere. On the first mass-spring test trajectory, the true model's output error rose from 0.0006 to 0.255.
  - Effort: large. Decide first: start all data at rest, or give the model an initial window of inputs and outputs.
  - Decision: the model gets an initial window of inputs and outputs, through `initial_state(u, y)`.
  - Check: a model with the true physics gets a near-zero `sim_rmse` on IO.

- [x] **2.3 Rollout inputs are one step late**
  - Files: `benchmark_platform/test/evaluator.py` (`evaluate_model`)
  - Why: the contract says `(x_k, u_k) -> x_{k+1}`, but the code uses `u_{k+1}`. The effect is negligible for the smooth inputs tested. With a step input, an exact discrete model's error rose from 3e-6 to 4e-3; with noise, from 2e-6 to 1e-2.
  - Effort: small. Predicted outputs at `x_{k+1}` must still use `u_{k+1}`.
  - Check: an exact discrete model driven by a step input has state RMSE below 1e-5.

- [x] **2.4 The power balance score is not zero for a correct model**
  - Files: `benchmark_platform/test/evaluator.py` (existing TODO)
  - Why: dH/dt is a forward difference, but power and dissipation are taken only at the start of the step. True models scored about 0.005 to 0.04, which can hide real differences.
  - Effort: medium
  - Check: the true model's score is clearly lower than today and shrinks as `dt` shrinks, at better than first order.

- [x] **2.5 The pendulum passivity score is always zero**
  - Files: `config/pendulum.yaml`, `benchmark_platform/test/evaluator.py`
  - Why: the pendulum data has zero input, so supplied power is zero. A deliberately non-passive model scored 0.0 on the pendulum and 0.96 on mass-spring.
  - Effort: small
  - Check: the same non-passive model scores above zero on the pendulum; with zero input the metric is null, not 0.

- [x] **2.6 Random draws are linked, within a run and between datasets**
  - Files: `phgen/generate.py`
  - Why: each run uses `seed + i` for both the initial state and the random input; their first draws had correlation 1.0. Also, datasets with 200 runs and seeds 42 and 43 share 199 of 200 input signals, a train/test leak. No shared initial states were found in the current local files.
  - Effort: small. This changes generated data, so regenerate it and do not compare with older scores.
  - Check: the correlation is near zero, neighbouring seeds share no signals, and the same seed still gives the same data.

- [x] **2.7 The Hamiltonian error penalises a harmless constant**
  - Files: `benchmark_platform/test/evaluator.py`
  - Why: a learned Hamiltonian is only known up to a constant, as the code says, but the offset is kept by default. A correct Hamiltonian shifted by 5 gets an error of 5.
  - Effort: small. Remove one offset per trajectory only if 2.1 keeps varying parameters.
  - Check: adding a constant to H does not change the score.

- [x] **2.10 One diverging model can break the results table**
  - Files: `benchmark_platform/test/evaluator.py`, `benchmark_platform/static/js/metrics-tab.js`
  - Why: a diverging model produced `Infinity`, which Python writes to the file but is not valid JSON. The browser's `res.json()` rejects the whole file, hiding every result.
  - Effort: small
  - Check: after a diverging run, the file parses as strict JSON, the table loads, and that run is marked as diverged.

## 3. Makes it harder to extend

- [x] **3.1 Any website can call the server, which runs uploaded code**
  - Files: `benchmark_platform/app.py`
  - Why: `CORS(app)` allows every origin and there is no login. The unused `/browse` endpoint also lists server folders. Do this before sharing the app, despite its place in this list.
  - Effort: small
  - Check: responses to another origin carry no CORS permission header, cross-origin upload and run requests are refused, `/browse` is gone, and the UI still works.

- [ ] **3.2 The benchmark platform has no automated tests**
  - Files: `tests/`, `benchmark_platform/`
  - Why: the existing tests cover only `phgen`, so changes to metrics or the run flow go unchecked.
  - Effort: medium
  - Check: tests cover both tracks, save and reload, each metric with a known answer, and one full run through the Flask test client.

- [ ] **3.3 Adding a system needs edits in several places**
  - Files: `phgen/systems/__init__.py`, `phgen/core/registry.py`, `tests/test_systems.py`, `benchmark_platform/app.py`
  - Why: the app has its own list and names (`mass_spring` versus `mass_spring_damper`). Tests claim to cover new systems automatically, but need a manual `_TEST_PARAMS` entry.
  - Effort: medium
  - Check: a dummy system needs only its class file and a config to appear in tests and the UI.

- [ ] **3.4 Adding or changing a metric means editing one large function**
  - Files: `benchmark_platform/test/evaluator.py`, `benchmark_platform/static/js/config.js`
  - Why: `evaluate_model` handles loading, simulation, scoring, printing and saving in about 200 lines. Labels are repeated in the frontend.
  - Effort: medium. Do 3.2 first.
  - Check: a dummy metric is added in one place and shows in the table; existing scores do not change.

- [ ] **3.5 Tracks are defined in several places**
  - Files: `benchmark_platform/app.py`, `benchmark_platform/train/runner.py`, `benchmark_platform/test/evaluator.py`, `benchmark_platform/templates/index.html`, `benchmark_platform/static/js/config.js`
  - Why: they can drift apart. The app offers `/tracks`, but the frontend does not use it.
  - Effort: small
  - Check: tracks are defined once, and the UI fills its list from `/tracks`.

- [ ] **3.6 The multisine input cannot be selected**
  - Files: `phgen/generate.py`, `phgen/control/__init__.py`
  - Why: `RandomMultisineInput` is not registered. Registering it alone is not enough, because only `RandomExcitation` receives the run seed.
  - Effort: small
  - Check: a config can select it, and the same seed gives the same signal.

- [x] **3.7 There is no README**
  - Files: `README.md` (new)
  - Why: setup, data layout and the model contract are only described in scattered docstrings.
  - Effort: small. Write it after 1.1 and 1.2.
  - Check: someone new can go from a clone to a scored example using only the README.

## 4. Cosmetic

- [x] **4.1 New results do not appear until the page is reloaded**
  - Files: `benchmark_platform/static/js/metrics-tab.js`
  - Why: the table is fetched only once after a successful load.
  - Effort: small
  - Check: finish a run, open the metrics tab without reloading, and see the new row.

- [x] **4.2 Source links are placeholders**
  - Files: `SOURCES.md`
  - Why: `URL_OF_PHGEN_PROJECT` and `URL_OF_SECOND_PROJECT` do not say where the code came from.
  - Effort: small. The project owner must supply the URLs.
  - Check: both links open and contain the listed commits.

- [ ] **4.3 Some comments and names do not match the code**
  - Files: `benchmark_platform/static/js/utils.js`, `benchmark_platform/test/dataset.py`, `benchmark_platform/test/evaluator.py`
  - Why: `fmtNumber` says 4 decimals but uses 8; the dataset docs describe a `states` key but the default is `x`; the evaluator docs mention sample key `t` but the code reads `time`.
  - Effort: small
  - Check: each comment matches the behaviour.