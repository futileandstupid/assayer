---
name: assayer-review
description: Execute witness-gated 4-lens adversarial review without target mutation.
---

# Assayer Witness-Gated Adversarial Review Skill

## Workflow
1. Verify baseline repository immutability digest via MCP tool `assayer_compute_digest`.
2. Validate cross-family epistemic model separation via `assayer_validate_routing`.
3. Run 4-lens witness-gated review via `assayer_review_workspace` or individual probes via `assayer_run_probe`.
4. Emit findings strictly with a verified witness receipt and `WholeClassClosureSpec`.
5. Keep GitHub PR review publication dry-run unless human confirmation grants `--apply`.
