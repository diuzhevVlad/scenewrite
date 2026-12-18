# SceneWrite

Use the relevant project skill in `.agents/skills/` when handling a capture, modeling a scene, preparing a splat reference or evaluating a revision. The camera convention, CLI and example are in [README.md](README.md).

- Keep capture inputs in `data/` and versioned results in `work/`. Keep recordings, scans, weights, derived views, local paths and identifiers out of published examples.
- Preserve the original registration and the last verified revision. Record assumptions, evidence and unresolved conflicts per part. Track camera corrections separately.
- Use working views for iteration. A reserved view used to choose an edit becomes a working view. Report shared dependencies such as a scan built over the entire sequence.
- Run `python3 -m unittest discover -s tests` for changes to capture handling. For Blender changes run `python3 examples/demo.py work/check-01` with a fresh destination.
