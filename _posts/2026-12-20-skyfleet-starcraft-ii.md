---
title: "My StarCraft II Bot Won All 48 Test Matches"
excerpt: "The fleet had won the fight. Then the enemy's last building flew off and hid in a corner, and my bot spent the rest of the clock looking in the wrong places. That one miss changed how it searches."
description: "Skyfleet, a hand-written StarCraft II bot, won 48 of 48 matches against the built-in Medium and Hard AI on four maps it never practised on. The practice game that exposed its blind spot, the search rule that fixed it, how far the result really travels, and a real match against Very Hard."
categories: [AI Gaming]
tags: [game-ai, strategy, python]
ai_gaming: true
episode: 3
game: StarCraft II
lab_chart: /assets/images/ai-gaming/durations.svg
finding: "One timeout exposed a blind spot in the way the fleet searched the map."
header:
  image: /assets/images/posts/2026-12-20-skyfleet-starcraft-ii/banner.jpg
  teaser: /assets/images/posts/2026-12-20-skyfleet-starcraft-ii/teaser.jpg
  caption: "A fleet, a hand-written rulebook, and a search that checks every corner of the map."
lab_teaser: /assets/images/ai-gaming/skyfleet.svg
chart_alt: "Skyfleet won 24 of 24 against Medium and 24 of 24 against Hard."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/94bcd5d82fb463404643be56ef258f9b3ab4e805/tutorials/bot-starcraft2/tutorial-16x9.mp4"
poster: /assets/images/ai-gaming/starcraft2-real.jpg
captions: /assets/ai-gaming/starcraft2-en.vtt
duration: "2:21"
demo_label: "StarCraft II: Skyfleet against the Very Hard AI, filmed in the real game"
---

The fleet had run out of targets. The game was still going.

In a practice match against Terran, the enemy's last buildings had lifted off and floated away into a corner of the map. My bot, Skyfleet, had 30 minutes of game time to finish the job. It spent the end of that match flying to all the wrong places. When the clock ran out, the test counted it as a miss.

Losing a game you've already won is a very specific kind of embarrassing. It's also the most useful thing that happened in the whole project. Here's the plan: what Skyfleet is, the blind spot that one game exposed, the final test on maps it had never seen, how far a perfect score really travels, and a real match against the game's Very Hard AI.

Code: [the Skyfleet strategy on GitHub](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/devtools/sc2/bots.py) (open source)

## Meet Skyfleet

Skyfleet is a Python program that plays Protoss through StarCraft II's official AI interface, using the open-source `python-sc2` library. Most of the time, its plan is enough. The interesting decision comes when the last enemy target disappears from view.

## How Skyfleet Works

Unlike the other experiments in this lab, there's **no neural network** here, and no training. Skyfleet is a *scripted agent*: rules I wrote by hand.

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-20-skyfleet-starcraft-ii/bot-loop-mobile.svg"><img src="/assets/images/posts/2026-12-20-skyfleet-starcraft-ii/bot-loop.svg" alt="Skyfleet's decision loop: read the game through the StarCraft II AI API, grow the economy, defend with a few Stalkers, build flying Void Rays; when the fleet is ready it attacks; if a target is in sight it fights, otherwise the fleet splits and sweeps the base locations, the map edges and the corners." style="width:100%"></picture>
  <figcaption>The bot runs this loop over and over during a game. The green box is the rule that changed after the practice miss.</figcaption>
</figure>

The game's AI interface hands the program a snapshot of what it can see (its units, buildings, resources and any visible enemies) and accepts commands back, such as "build this" or "attack there". Skyfleet's rules work through a simple plan: grow the economy, keep a few Stalkers at home against early attacks, build up a fleet of flying Void Rays, and attack when the fleet is ready.

Why bother with hand-written bots in an AI lab? Because they're the **baselines** that learned agents have to beat. A scripted bot is predictable, easy to debug, and gives you an honest bar to clear. It's also a great way to discover what the hard parts of a game actually are, which is exactly what happened next.

## The Blind Spot

"Check the usual base locations" sounds like a perfectly sensible rule, right up until the opponent parks a flying building somewhere no one would ever build a base.

So I changed the search. Now, when the fleet has nothing in sight, it splits up and sweeps the base locations, then the edges of the map, then the corners. The bot always has a concrete job, even when it has no new information.

## Four Maps It Had Never Seen

Before the final test, I froze the code: no more changes. Then I played four maps Skyfleet had never practised on, against all three races, two games per race at each difficulty. That's six games per map on Medium and six on Hard.

| Test map | Medium wins | Hard wins |
|---|---:|---:|
| Ephemeron | 6/6 | 6/6 |
| World of Sleepers | 6/6 | 6/6 |
| Disco Bloodbath | 6/6 | 6/6 |
| Winter's Gate | 6/6 | 6/6 |
| **Total** | **24/24** | **24/24** |

The target, set before testing, was at least 95% against Medium and 70% against Hard. The longest Hard win took about **12 minutes and 42 seconds** of game time.

## Watch It in the Real Game

{% include ai-gaming-note.html %}

This video is a different game from the 48: a demonstration match on Triton against the built-in **Very Hard** AI, played by the same frozen bot on my PC and filmed in the real game window. It's cut to the fights. Only the camera moves to follow the action; every command comes from the bot. Skyfleet wins, and near the end the opponent offers to surrender.

I filmed it against the other two races as well. Both videos are in the [AI Gaming Lab]({{ '/ai-gaming/' | relative_url }}).

## How Far Does a Perfect Score Travel?

Not as far as "48 out of 48" makes it sound, and I'd rather say that myself.

- **The built-in AI struggles with Void Rays.** A human who recognises the strategy would probably attack early, before the fleet is ready.
- **Hard isn't that hard.** There are several stronger difficulty levels above it.
- **Very Hard is a step up.** In a tougher test round, Skyfleet won 19 of 24 against Very Hard, but only 16 of 24 against Harder, one short of the 17 the rule asked for. So that round failed, and the video says so.
- **I can't prove how much the new search helped.** The practice timeout gave me a reason to change the code, but to measure the effect I'd need to play both versions under matched conditions. The final test alone can't tell me that.

## How I Tested It

- **Frozen code.** No changes once the final test started.
- **New maps only.** None of the four maps was used in practice.
- **Targets set first.** The pass rule was written down before the first game.
- **Every game recorded.** All 48 match records are public, so you can check them yourself.

## Limitations

- **Hand-written rules.** Skyfleet doesn't learn; it does what I told it to.
- **Built-in opponents only.** No human players, and no online ladder in these tests.
- **One strategy.** A player who expects a Void Ray rush can counter it.

## Try It

If you play StarCraft II, watch the video above and ask yourself where you'd have attacked Skyfleet early. That's its weakest moment, and the next version needs to survive it. Skyfleet lives in [BOT-MMORPG-AI, my free project for making your own game AI](https://ruslanmv.com/BOT-MMORPG-AI/).

[Check all 48 match records](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/starcraft2-results/final.jsonl) · [Read the protocol](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/starcraft2-task.md) · [Inspect the strategy](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/devtools/sc2/bots.py) · [See all the experiments in the AI Gaming Lab]({{ '/ai-gaming/' | relative_url }})

*Next in this series: [when the AI really plays: CarRacing and Miniworld]({{ '/blog/ai-really-plays' | relative_url }}).*
