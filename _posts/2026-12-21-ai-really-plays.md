---
title: "When the AI Really Plays: CarRacing and Miniworld"
excerpt: "Until now my game models only watched. In these two games nobody helps: the AI looks at the screen and makes every steering move and every step itself, on tracks and rooms it has never seen."
description: "Two small AI players that act, not just watch: one steers a car in CarRacing from the picture alone, the other finds a red box in a 3D room in Miniworld. Tested on tracks and rooms they never trained on, against simple baselines, with pass rules written before the test."
categories: [AI Gaming]
tags: [game-ai, computer-vision, pytorch]
ai_gaming: true
episode: 4
game: CarRacing + Miniworld
finding: "Steering from the picture alone, the AI covered 58% of 10 new tracks. Driving straight covered 8%."
header:
  image: /assets/images/posts/2026-12-21-ai-really-plays/banner.jpg
  teaser: /assets/images/posts/2026-12-21-ai-really-plays/teaser.jpg
  caption: "Real CarRacing footage on a track the AI never trained on. Every steering move comes from the model."
lab_teaser: /assets/images/ai-gaming/play.svg
chart_alt: "CarRacing, track covered on 10 new tracks: our AI 58%, teacher 79%, straight 8%, random 5%. Miniworld, red box reached in 20 new rooms: our AI 20, random 4, always forward 1."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-carracing-play/tutorial-16x9.mp4"
captions: /assets/ai-gaming/carracing-play-en.vtt
duration: "2:03"
demo_label: CarRacing
poster: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-carracing-play/thumbnail.jpg"
---

Up to now, my game AIs have been spectators.

The SuperTuxKart model watches a race and says whether a kart is close. The FlightGear model looks at the screen and says which way the plane is leaning. Useful, but there's a big difference between an AI that can *tell* and one that can *play*.

So this time nobody else holds the controls. The AI sees the game, picks a move, sees what happened, and picks again, dozens of times a second. That loop is what playing actually is.

Here's the plan: a car that steers itself in CarRacing, a little explorer that finds a red box in Miniworld, the scores on tracks and rooms neither had ever seen, and why you can trust that the footage isn't a lucky take.

Models: [CarRacing](https://huggingface.co/ruslanmv/autoteach-carracing-play) · [Miniworld](https://huggingface.co/ruslanmv/autoteach-miniworld-play) (both free)

## CarRacing: Steering From Pixels

{% include ai-gaming-note.html %}

*Real gameplay with an AI-generated voice. Nobody else drives: every steering move comes from the model.*

[CarRacing](https://gymnasium.farama.org/environments/box2d/car_racing/) is a top-down racing game from Gymnasium. The AI gets only the picture. Fifty times a second it chooses how to steer, anywhere from hard left to hard right.

To be upfront: it doesn't choose the speed. Gas and brake come from a simple speed rule, and every driver I compare it with uses the same rule. So it's a *hybrid* driver: the steering is learned, the speed isn't.

How did it learn? A teacher driver went first. The teacher cheats a little, because it reads the track layout directly, so I don't ship it. A small model then watched the teacher and learned to steer from the picture alone.

### The Final Test: 10 New Tracks, 20 Seconds Each

| Driver | Track covered | On grass |
|---|---:|---:|
| **Our AI (steers from the picture)** | **58%** | **0%** |
| Driving straight | 8% | 70% |
| Random steering | 5% | 79% |
| Teacher (reads the track, not shipped) | 79% | 0% |

I wrote the pass rule before the test: at least 25 points more than driving straight, at least 40% overall, and no more than 25% of the time on grass. **It passed.**

It's still slower than its teacher, and in 20 seconds nobody finishes a lap.

## Miniworld: Find the Red Box

<video controls preload="none" playsinline width="100%" poster="https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-miniworld-play/thumbnail.jpg" aria-label="Miniworld tutorial">
  <source src="https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-miniworld-play/tutorial-16x9.mp4" type="video/mp4">
  <track kind="captions" label="English" srclang="en" src="{{ '/assets/ai-gaming/miniworld-play-en.vtt' | relative_url }}" default>
</video>

[Open the Miniworld video in a new tab (1:56)](https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-miniworld-play/tutorial-16x9.mp4)

[Miniworld](https://github.com/Farama-Foundation/Miniworld) drops you into a 3D room with a red box somewhere in it. The AI sees the room in first person, just like you would.

Before every move, the model answers one question: where's the red box? **Left, ahead, right, or not visible.** A fixed rule, written before any test, turns that answer into a move: turn toward the box, walk when it's ahead, and turn to search when it's out of sight. Another hybrid: "where is it?" is learned, the moves aren't.

| Player | Reached the box | Average steps |
|---|---:|---:|
| **Our AI** | **20 / 20** | **34** |
| Random moves | 4 / 20 | 164 |
| Always forward | 1 / 20 | 171 |

The pass rule asked for at least 40 points better than the best simple player and at least 70% of the rooms. **It passed**, in a fraction of the steps.

## Why You Can Trust the Footage

A lucky run is easy to film and easy to fool yourself with. So both videos follow three rules:

- **New places only.** The filmed track (305) and the rooms weren't used in training.
- **The filmed run is the tested run.** I recorded the video again from the saved model and checked it against the test log. The decisions and scores on screen match what the test recorded.
- **Baselines are labelled.** Driving straight, random moves and the teacher are never passed off as our AI.

The voice in both videos is AI-generated, and the videos say so.

## Limitations

- **These are practice worlds.** They don't look like the games you play. They're where I check that a model can really control something before I try a harder game.
- **Half learned, half rules.** The CarRacing speed and the Miniworld moves are simple fixed rules, not AI.
- **Short and simple.** 20-second drives, and one room. The harder four-room version of Miniworld hasn't been tested yet.

## Try It

Pause the CarRacing video just before a bend. Would you steer now, or wait? Then watch what the model chose. In Miniworld, say "left, ahead, right or not visible" out loud before the panel shows its answer. It's harder than it looks.

[CarRacing model card and test](https://huggingface.co/ruslanmv/autoteach-carracing-play) · [Miniworld model card and test](https://huggingface.co/ruslanmv/autoteach-miniworld-play) · [More videos in the BOT-MMORPG-AI Game Library](https://ruslanmv.com/BOT-MMORPG-AI/games.html) · [See all the experiments in the AI Gaming Lab]({{ '/ai-gaming/' | relative_url }})

Credits: CarRacing-v3 from Gymnasium (Farama Foundation, MIT licence). Miniworld by the Farama Foundation (Apache-2.0).

*New to the series? [Start with the SuperTuxKart model that was 100% sure and wrong]({{ '/blog/supertuxkart-confidence' | relative_url }}).*
