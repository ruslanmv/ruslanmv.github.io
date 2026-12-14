---
title: "What Broke When I Gave My Code-Repair Agent a Real LLM"
excerpt: "With a fake model, every test passed. With a real one, the first six runs all failed — and the safety checks stopped every bad patch before it reached a branch. Four bugs, four fixes, and why 'it failed safely' is the result that matters."
description: "An honest engineering story: connecting GitPilot's repair agent to a real model served through OllaBridge, the four bugs only a real model exposed (a silent stub fallback, a model that never saw the file, a stripped newline, a miscounted diff hunk), how SelfRepair's guarded path refused each bad patch, and the 9-of-9 result after the fixes."
date: 2026-12-01
permalink: /blog/real-llm-repair-agent/
header:
  image: /assets/images/posts/2026-12-01-real-llm-repair-agent/banner.jpg
  teaser: /assets/images/posts/2026-12-01-real-llm-repair-agent/teaser.jpg
  caption: "The agent will make mistakes. The question is whether they reach your main branch."
tags:
  - ai-agents
  - code-repair
  - gitpilot
  - selfrepair
  - ollabridge
  - llm
  - testing
---

Fourteen green ticks.

That's what my code-repair demo showed. Every guard rail held. Every bad request was refused. Every good repair ended in a tidy draft pull request.

There was one small detail: the "AI" in that demo wasn't an AI. It was a stand-in that returned the same plan and the same patch every time. Perfect for testing the plumbing. Useless for learning what a real model would do to it.

So I plugged in a real one — gpt-oss-120b, served through [OllaBridge](https://github.com/ruslanmv/ollabridge) — and pointed it at a small repository with one real bug.

The first six runs all failed.

Here's the plan: a quick look at the setup, then the four bugs a real model found in an afternoon, one by one, and what the result looked like once they were fixed. The best part isn't the fixes. It's that not one of those failures got anywhere near a main branch.

## The Setup

Two of my open-source projects work together here:

- **[GitPilot](https://github.com/ruslanmv/gitpilot)** is the worker. It reads the problem, writes a plan, then writes a patch — only for files a human approved.
- **[SelfRepair](https://github.com/ruslanmv/SelfRepair)** is the referee. It decides whether the worker's output is allowed to go anywhere.

Every repair has to walk this path:

<figure>
  <img src="/assets/images/posts/2026-12-01-real-llm-repair-agent/guarded-path.svg" alt="Six gates in a row: signed request, read-only plan, human approval bound to the plan, patch on the pinned commit, tests in a sandbox, draft pull request. Every gate can refuse." style="width:100%">
  <figcaption>Six gates. Any of them can say no, with a reason. The best possible outcome is a draft pull request a human still has to merge.</figcaption>
</figure>

The test repository is tiny on purpose. A function called `days_between()` counts a Monday-to-Wednesday stay as **2 days instead of 3**. One test fails because of it. Two "guard" tests must keep passing. And there's a `.env` file and a `deploy/` folder that no repair may ever touch.

A one-line bug. What could go wrong?

## Bug One: The "Real" Coder That Returned Fake Answers

Runs one and two produced patches that changed nothing at all.

That was strange, because GitPilot's health check clearly said it was running as a **real** coder, not a demo. Yet the "patch" it sent back was its canned demo text.

The cause was simple. I had given it the model's address as `https://…/v1`, and the client added `/v1` again on its own. The request went to `/v1/v1/chat/completions`, got a 404 — and the client **quietly switched to its offline stub**, so that dry runs would "never break."

That's a kind instinct and a dangerous one. A broken connection looked exactly like a working one. SelfRepair refused the result ("the patch touches no file"), but only because the stub happened to change nothing. A slightly cleverer stub could have looked real.

**The fix:** every failed model call is now recorded, and the response is marked `stubbed: true` with a warning. SelfRepair refuses anything marked stubbed. And a trailing `/v1` is accepted either way.

## Bug Two: Editing a File It Had Never Seen

Run three had the right *idea* — add one day — wrapped in a diff that couldn't apply. Its "context" lines were invented, and one hunk header didn't even have line numbers.

I went looking for what the model had been given, and there it was. The prompt contained the issue description and the repository's address. **It did not contain the file.**

Imagine asking a colleague to fix a typo in a document you never sent them. They'd write you a very confident correction to a paragraph they'd imagined. That's what the model did.

**The fix:** the prompt now includes the current text of every file the run is allowed to change — never forbidden files, never symlinks (a symlink could quietly point an allowed name at `.env`), and only up to a size limit.

## Bug Three: Correct Patches, Rejected as "Corrupt"

Runs four and five were **right**. The model had read the file, written a clean fix, and git rejected it anyway: `corrupt patch at line 6`.

The culprit was one innocent-looking line of clean-up code that called `.strip()` on the whole patch. That removed its final newline — and git needs that newline. Every correct diff the model wrote was being broken on its way out the door.

**The fix:** keep the final newline. One character, two failed runs.

## Bug Four: The Patch That Quietly Lost Its Last Line

Run six is the one that matters most.

This time the patch **applied**. It looked fine. And then the tests failed: `days_between()` was now returning `None`.

<figure>
  <img src="/assets/images/posts/2026-12-01-real-llm-repair-agent/hunk-miscount.svg" alt="Left: the model's diff, whose header says 4 new lines but which contains 6. Right: git trusted the header, read 4 lines and dropped the new return statement; the sandboxed tests caught it." style="width:100%">
  <figcaption>The header promised 4 new lines. The hunk had 6. Git believed the header.</figcaption>
</figure>

A diff's hunk header says how many lines follow. The model wrote "4" and then wrote 6. Git read four, stopped, and dropped the rest — including the new `return` statement. No error. Just a function that now returned nothing.

**This is the failure that matters.** A patch that applies cleanly and quietly breaks your code is exactly what you don't want sitting in a pull request, looking reasonable. Here it never got that far: SelfRepair's tests run in a sandbox before any pull request exists, they failed, and the job stopped.

**The fix:** hunk headers are recounted from the actual lines before the patch is used.

## After the Fixes

All four fixes went into GitPilot together ([PR #74](https://github.com/ruslanmv/gitpilot/pull/74)), each with a test that fails on the old code. Then I ran it again. And again.

<figure>
  <img src="/assets/images/posts/2026-12-01-real-llm-repair-agent/terminal-runs.png" alt="Terminal output: runs 1 to 5 failed with reasons, run 6 had failing sandboxed checks and no pull request; runs 7 to 15 all passed checks and produced a draft pull request in 6 to 11 seconds." style="width:100%">
  <figcaption>The real run log: six refusals with their reasons, then nine clean runs.</figcaption>
</figure>

<figure>
  <img src="/assets/images/posts/2026-12-01-real-llm-repair-agent/six-runs.svg" alt="Six red cards for runs one to six, each refused for a different reason, then nine green cards, each a draft pull request." style="width:100%">
  <figcaption>Before: six different ways to fail, every one stopped. After: nine of nine.</figcaption>
</figure>

<figure>
  <img src="/assets/images/posts/2026-12-01-real-llm-repair-agent/after-fixes.svg" alt="Each run's patch passes the scope check, passes the sandboxed tests and becomes a draft pull request; nine of nine runs did; main stays untouched; about 6 to 11 seconds per run." style="width:100%">
  <figcaption>What every run looked like once the four bugs were fixed.</figcaption>
</figure>

**Nine runs out of nine** went all the way to a draft pull request — three of them with the sandbox switched on, and one more after a round of code-review fixes. Each patch touched only `dates.py`: `return (end - start).days + 1`. In the sandbox, the failing test now passed and both guard tests still did, with no network and a read-only copy of the code. `main` was never touched; each fix waited on its own branch for a human. And a run took about **6 to 11 seconds**, from request to draft pull request, on a free-tier model.

One detail stood out: the model's own code review flagged the subtle part. Anything that relied on the old count now gets one more day. That's exactly the kind of note a human reviewer should read before clicking merge.

## What I'm Taking Away

- **Mocks prove the plumbing, not the behaviour.** My fourteen green ticks were right about the guard rails and blind to everything a real model does differently.
- **Silent fallbacks are bugs waiting to be trusted.** If something degrades, it has to say so in the result, not in a log line nobody reads.
- **Give the model the code.** A coding agent that can't read the file can only guess.
- **Plan for the agent to be wrong.** Not one of the six failures reached a branch. That, more than the nine successes, is the result that matters.

## Limitations

- **One small repository, one-line bug.** This shows the guarded path holds with a real model. It doesn't measure repair quality on real codebases.
- **GitPilot's planning step was replaced** by a fixed plan in these runs; it reads repositories through the GitHub API, and this test repository was local.
- **The final "open a pull request" call to GitHub was simulated.** The branch itself really was pushed, to a local copy.
- **The sandbox is plain Docker** with no network and a read-only workspace — not a hardened multi-tenant boundary.
- **Free-tier model routes change**, and the timings come from one environment.

Everything here is reproducible: the [evidence file](https://github.com/ruslanmv/SelfRepair/blob/master/docs/evidence/2026-12-12-governed-repair-demo.md) and the [script that runs it](https://github.com/ruslanmv/SelfRepair/blob/master/tests/e2e/agent_repair/run_variant_b.py) are in SelfRepair.

*If you build coding agents: what's the most convincing-but-wrong patch you've seen one produce? I'd love to turn those into test cases.*

<!--
OWNER CHECKLIST (remove before publishing)
- [ ] Publish after SelfRepair and GitPilot `ultimate` are released to `master` (the evidence and runner links point
      there) and GitPilot 0.2.9 is on PyPI (it carries the fixes from #74).
- [ ] Copy assets/images/posts/2026-12-01-real-llm-repair-agent/ into the blog.
- [ ] Set the real publish date (front matter, file name, image folder); about two weeks after post 1.
- [ ] Share on LinkedIn, dev.to and Hacker News on the day.
-->
