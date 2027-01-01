## Summary

<!-- What changed, and which issue does it address? Use `Closes #123` for a complete fix or
`Refs #123` when follow-up work remains. -->

## Checks run

- [ ] `python engine/tools/testcases.py` (synthetic gate)
- [ ] `python engine/tools/testcases.py --real` (real-model gate, or explain why it was unavailable)
- [ ] `python engine/tools/selftest.py` (legacy gate, when relevant)
- [ ] `python bench/run_round.py --synthetic-only` (when the bench changes)

## Data and model safety

- [ ] No private data, model weights or secrets were added
- [ ] New sources have a public URL and licence recorded
- [ ] Documentation and measured claims match the checked-in artifacts

## Notes for reviewers

<!-- Mention skipped checks, platform assumptions and any follow-up issue. -->
