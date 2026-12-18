# Contributing to SceneWrite

A useful first contribution is a small example that exposes a reconstruction error. You can also improve the docs, add a camera adapter or test an optional tool on another machine. Most changes need only Python and NumPy.

## Choose a path

| You have | Start here | Include in your change |
|---|---|---|
| A bug or setup failure | [Open an issue](https://github.com/diuzhevVlad/scenewrite/issues/new) | OS, versions, minimal command, expected and actual output, sanitized log |
| A camera or dataset format | [Camera contract](docs/cameras.md) and [import tests](tests/test_imports.py) | Tiny fixture, pose direction, pixel origin, units and split handling |
| A SLAM, segmentation or rendering tool | [Optional tools](docs/tools.md) | Isolated install plan, offline probe, example command, platform limits |
| A fitting improvement | [Benchmark](docs/benchmark.md) | Baseline, candidate, error by case, runtime including preprocessing, failure examples |
| An agent workflow | [Project skills](.agents/skills) | A concrete user request and an observable way to check the result |

For larger changes, describe the use case in an issue before investing in a new dependency or public interface.

## Make a pull request

1. Fork the repository, clone your fork and create a branch. Contributors with write access can branch directly.
2. Run the tests from the checkout. The default suite uses synthetic inputs and runs without Blender, weights, a GPU or Docker.

```bash
git switch -c improve-camera-import
uv run --locked python -m unittest discover -s tests
uvx ruff check scenewrite scripts tests examples
```

3. Add a regression test for behavior changes. For Blender changes run `uv run --locked python examples/demo.py work/pr-check` in a fresh directory. For tool changes run the relevant [smoke test](docs/tools.md#smoke-tests-with-real-outputs) and list anything you could not verify.
4. Review the staged diff and run `git diff --cached --check`. Keep recordings, personal information, local paths, weights and generated environments private. Share only small synthetic examples or material you have permission to publish.
5. Push your branch and [open a pull request against main](https://github.com/diuzhevVlad/scenewrite/compare). Explain the problem, what changed, how to reproduce it and which limitations remain.

## For experimental results

Keep the same inputs, camera poses, split and metrics across compared methods. Once an evaluation view has influenced an edit, report it as development evidence. Save raw runs locally using [the workspace workflow](docs/guide.md#organize-a-project). Share a compact, sanitized result table when possible. A reproducible negative result is welcome.
