---
title: "My StarCraft II bot won all 48 test matches"
excerpt: "Skyfleet could win a battle and still lose the clock. A flying building in a corner changed how I programmed the search."
categories: [AI Gaming]
tags: [game-ai, strategy, python]
ai_gaming: true
episode: 3
game: StarCraft II
lab_chart: /assets/images/ai-gaming/durations.svg
finding: "One timeout exposed a blind spot in the way the fleet searched the map."
header:
  teaser: /assets/images/ai-gaming/skyfleet.svg
chart_alt: "Skyfleet won 24 of 24 against Medium and 24 of 24 against Hard."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/94bcd5d82fb463404643be56ef258f9b3ab4e805/tutorials/bot-starcraft2/tutorial-16x9.mp4"
poster: /assets/images/ai-gaming/starcraft2-real.jpg
captions: /assets/ai-gaming/starcraft2-en.vtt
duration: "2:21"
demo_label: "StarCraft II: Skyfleet against the Very Hard AI, filmed in the real game"
---

{% include ai-gaming-note.html %}

The fleet had run out of targets. The game was still going.

In a practice match against Terran, the last buildings had lifted off and hidden in a corner. Skyfleet had 30 minutes of game time to win. It spent the end of the match looking in the wrong places. When the clock ran out, the test counted it as a miss.

## What should a bot do when it sees nothing?

Skyfleet is a Python program that plays Protoss through the StarCraft II AI interface. I wrote its rules by hand. It builds an economy, trains a few Stalkers for early defense, then sends out flying units called Void Rays.

The interesting decision comes when the last visible target disappears. Checking the usual base locations sounds sensible until the opponent moves a building somewhere no one would build a base.

I changed the search rule. When the fleet has no target in sight, it splits up and sweeps the base locations, the edges and the corners. That gives the bot a specific job even when it has no new information.

## Four maps the bot had never practiced on

I froze the code before the final test. I used four new maps, played against all three opposing races, and ran two games per race at each difficulty. Each map therefore contributed six games on Medium and six on Hard.

| Test map | Medium wins | Hard wins |
|---|---:|---:|
| Ephemeron | 6/6 | 6/6 |
| World of Sleepers | 6/6 | 6/6 |
| Disco Bloodbath | 6/6 | 6/6 |
| Winter’s Gate | 6/6 | 6/6 |
| **Total** | **24/24** | **24/24** |

The target, set before testing, was at least 95% against Medium and 70% against Hard. The longest Hard win took about 12 minutes and 42 seconds of game time.

## How far does that result travel?

The built-in opponent has trouble defending against Void Rays. Hard also sits below several stronger difficulties. I would expect a player who recognizes the strategy to try an early attack before the fleet is ready.

The 48 wins tell us how this version played against these opponents. To measure how many wins the new search rule contributed, I would need to compare both versions under matched conditions. The practice timeout gave me a reason to change the code, but the final test alone cannot tell me the size of that effect.

## Watch it in the real game

The video above is a different game from the 48: a demonstration match on Triton against the built-in **Very Hard** AI, played by the same frozen bot on my PC and filmed in the real game window. It is cut to its fights. Only the camera was moved to follow the action; every command came from the bot. Skyfleet won, and near the end the opponent offers to surrender.

Very Hard is two steps above the final test, and I won't pretend the bot owns it. In a harder test round it won 19 of 24 against Very Hard, but only 16 of 24 against Harder, one short of the 17 the rule asked for. So that round failed, and the video says so.

[Check all 48 match records](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/starcraft2-results/final.jsonl) · [Read the protocol](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/starcraft2-task.md) · [Inspect the strategy](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/devtools/sc2/bots.py)

Want to see what happens when the agent learns from images? [Try the FlightGear experiment]({{ '/blog/flightgear-level-flight' | relative_url }}).
