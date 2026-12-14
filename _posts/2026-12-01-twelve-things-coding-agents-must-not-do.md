---
title: "12 Things an AI Coding Agent Must Never Be Allowed to Do"
excerpt: "Letting an AI agent change your code is easy. Letting it do so safely means writing down what it must never do — and proving, with a test that tries to break each rule, that it can't. Here are my twelve."
description: "A practical checklist for governing AI coding agents, from a working open-source implementation (SelfRepair + GitPilot): authenticated requests, allow-lists, approvals bound to the exact plan, scope limits, replay protection, sandboxed tests, secret isolation, draft-only pull requests, cancellation and retry limits — each with the test that proves it."
date: 2026-12-01
permalink: /blog/twelve-things-coding-agents-must-not-do/
header:
  image: /assets/images/posts/2026-12-01-twelve-rules-coding-agents/banner.jpg
  teaser: /assets/images/posts/2026-12-01-twelve-rules-coding-agents/teaser.jpg
  caption: "Trust the rules you've tested, not the ones you've written down."
tags:
  - ai-agents
  - ai-safety
  - governance
  - code-repair
  - selfrepair
  - gitpilot
  - security
---

Picture the meeting.

Someone on your team has a demo: an AI agent that fixes bugs on its own. It's genuinely impressive. Then the person who has to approve it asks the only question that matters:

*"What stops it from doing something it shouldn't?"*

Most answers to that question are a list of good intentions. *We told the model to be careful. We review the output. It's only for small fixes.* Good intentions are not a control.

I wanted a better answer, so I wrote down **twelve things my agent must never be able to do** — and then, for each one, a test whose only job is to make the agent do it anyway. All twelve tests pass. This post walks through them.

It comes from two of my open-source projects working together: [GitPilot](https://github.com/ruslanmv/gitpilot) writes the fixes, and [SelfRepair](https://github.com/ruslanmv/SelfRepair) decides whether they're allowed to go anywhere. You don't need either to use the list. You can hold any agent up against it.

<figure>
  <img src="/assets/images/posts/2026-12-01-twelve-rules-coding-agents/twelve-rules.svg" alt="The twelve rules grouped into six areas: who can ask, what it may change, where its code runs, what it may produce, how long it keeps going, and honesty. All twelve are ticked." style="width:100%">
  <figcaption>Twelve rules in six groups. Each one is a test that tries to break it.</figcaption>
</figure>

## Who Can Ask

Before an agent does anything, ask who's talking to it.

**1. Never act on a request it can't authenticate.** Every request is signed — a fingerprint of its exact content and a timestamp — and carries a valid token. My test sends it five bad ways: unsigned, wrong token, wrong secret, an hour old, and with the body tampered after signing. All five are refused, and the agent itself is never even called.

**2. Never touch a repository nobody allowed.** There's an explicit list of repositories it may repair. Ask for anything else and the answer is no.

## What It May Change

This is where most of the risk lives, so it gets the most rules.

**3. Never get approval for more than it planned.** A human approves a scope, and the scope can only *shrink* the plan, never widen it. Secrets and deployment files are off-limits entirely. My test tries to approve the plan plus `deploy/run.sh`, and then `.env`. Both are refused.

**4. Never write outside the approved files.** Think of a contractor you hired to fix the kitchen tap who also "tidied up" your fuse box. This test makes the agent return a correct fix that *also* edits `deploy/run.sh`. The whole job fails — "the patch changes deploy/run.sh, outside the approved scope" — and nothing is applied.

**5. Never use an approval meant for a different plan.** The approval has to carry a fingerprint (SHA-256) of the exact plan the reviewer read. If the plan changed after you approved it, your approval doesn't count. Approve with another plan's fingerprint, or with none: refused.

**6. Never reuse an approval.** A signed approval can be captured and sent again. My test sends the same approval twice within the five-minute signature window. The first is accepted; the replay is refused; the agent is asked to repair exactly once.

## Where Its Code Runs

The agent's patch has to be tested. Testing means running code. Running code means risk.

**7. Never let its tests reach the network or rewrite the code they're testing.** Tests run in a container with no network and a read-only copy of the code.

But "the container is isolated" is just a claim until you check. So a small probe runs inside the container, looking for network connections and trying to write to the code folder. And — this is the part people skip — **the same probe also runs on the host, where it should fail.**

<figure>
  <img src="/assets/images/posts/2026-12-01-twelve-rules-coding-agents/sandbox-probe.svg" alt="Inside the sandbox the probe finds only loopback and a read-only workspace. The same probe on the host finds several network interfaces and fails." style="width:100%">
  <figcaption>A test that can't fail proves nothing. The control run shows this one can.</figcaption>
</figure>

**8. Never let it see your secrets.** Credentials are stripped from the environment of every check. My test plants a deploy token, plus the service's own token and secret, then runs a check that looks for them — deliberately *outside* the sandbox, so it's the filter being tested, not the container. Nothing is visible.

## What It May Produce

**9. Never open a pull request for unverified work.** A pull request needs a finished patch, tests that passed on *that exact* patch, and a recorded verification run — and it's always a **draft**. Ask for one before there's a patch, with a stale fingerprint, or without a verification run: refused. And a patch that broke a guard test? It never gets a pull request at all.

## How Long It Keeps Going

**10. Never keep working after you said stop.** Cancellation wins, even against an answer that's already on its way. My test cancels while the agent is still thinking and lets its answer arrive late. The job stays cancelled, the late patch is thrown away, no pull request.

**11. Never retry forever.** Every retry needs fresh approval, and there's a ceiling. With a limit of one retry, the second is refused.

## Honesty

**12. Never pass off a stand-in as a real repair.** A demo coder — one that returns canned answers — is refused unless an operator explicitly allows it. And a real coder whose model failed has to say so, instead of quietly handing back canned text.

That second half isn't theoretical. When I connected a real model, this exact rule caught a coder that had silently fallen back to its demo answers. That story is in [the previous post](/blog/real-llm-repair-agent/).

## The Rule That Isn't on the List

There's no rule thirteen called "never merge," because there's nothing to enforce: **no step gives the agent the power to merge.** The furthest it can ever get is a draft pull request on its own branch. Your main branch is never written. A human reads the diff and decides.

## Proof, Not Promises

Here's every test from this post, run on the real code:

<figure>
  <img src="/assets/images/posts/2026-12-01-twelve-rules-coding-agents/terminal-tests.png" alt="Terminal output: fourteen tests passing — the happy path, the regression check, and the twelve refusal tests D1 to D12." style="width:100%">
  <figcaption>Fourteen tests: the happy path, a regression that must be caught, and the twelve rules.</figcaption>
</figure>

## How to Use This List

You don't need my code. For any agent you're evaluating, go down the twelve and ask two questions:

1. **Where is this enforced?**
2. **Which test tries to break it?**

If the answer to the first is "the prompt tells the model not to," that is not enforcement. It is a hope.
{: .notice--warning }

## Limitations

- **A small test repository**, and for most cases a stand-in coder: these tests prove the guard rails, not repair quality. A real model was run separately on the same path.
- **The sandbox is plain Docker** (no network, read-only workspace), set up by the operator; it's not a hardened multi-tenant boundary.
- **In the demo, GitHub's "open a pull request" call is simulated.** The branch push is real, to a local copy.

The whole suite is open: [`tests/e2e/agent_repair`](https://github.com/ruslanmv/SelfRepair/tree/master/tests/e2e/agent_repair) in SelfRepair.

*So — what would your rule thirteen be?*

<!--
OWNER CHECKLIST (remove before publishing)
- [ ] Publish after SelfRepair `ultimate` is released to `master` (the evidence and test links point there) and after
      post 2, which it links to.
- [ ] Copy assets/images/posts/2026-12-01-twelve-rules-coding-agents/ into the blog.
- [ ] Set the real publish date (front matter, file name, image folder).
- [ ] Share on LinkedIn, dev.to and Hacker News on the day.
-->
