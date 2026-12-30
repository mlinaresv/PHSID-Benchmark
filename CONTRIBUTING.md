# Submit a method to the leaderboard

1. Generate the datasets with `phs-benchmark data` and run your method in the app.
2. In **Results**, press **Export** next to the run and unzip the download. It contains
   `leaderboard/submissions/<system>/<track>/<method>/` with your script, hyperparameters, trained model
   (at most 10 MB) and metrics.
   The leaderboard shows the `Summary:` at the top of your script, so write it before the run (see the
   [README](README.md#what-the-model-provides)).
3. Optional: check it with `phs-benchmark verify <that folder>`.
4. Fork this repository on GitHub. In your fork, choose **Add file > Upload files**, drag the
   `leaderboard` folder there and commit it.
5. Open a pull request. Change nothing outside the submission folder.

From a clone of your fork, this command replaces steps 2 and 4. Point at the method in the results table to see
the ID of the run. Commit the result:

```bash
phs-benchmark export run_1 --method "My method" --author "My name" --link https://...
```

**To update your entry,** submit it again with the same method name and author. The pull request replaces the
folder, and git keeps the old version.

**To submit your own version of someone else's method,** give it another name, such as `GP-PHS (Ada)`. The
automatic check fails if a submission would replace the entry of another author. `gp phs` and `GP-PHS` count
as the same name.

**Everything in the folder becomes public** under the licence of this repository.

## What is checked

An automatic job evaluates your model on the reference test set. Every metric must match yours within 1 %
(or 0.000001). The script may use the packages that `phs-benchmark[kan,gp]` installs; ask in the pull request
if you need another one.

This shows that the model gives those metrics. It does not show how the model was trained. Train only on
the training set: nothing in the test set may be used to train a model, although anyone can generate it. You
may use the test metrics to evaluate your models and to choose which one to submit.

## For maintainers

- Read `train.py` before approving the workflow of a new contributor, and again before merging. The check
  runs the submitted code, which could be written to fool it.
- There is no single best metric. The job prints the old and new values; decide whether the update is better.
- Check that an updated entry comes from its original author. The job only compares the author names, which
  anyone can type, so also look at the GitHub account. If the author's name really changed, you can merge
  although the job fails.
- Raise `BENCHMARK_VERSION` in `benchmark_platform/paths.py` when a change alters the scores. Older entries
  then leave the site until they are submitted again.
