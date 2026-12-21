---
title: "When the AI really plays: CarRacing and Miniworld"
excerpt: "Most of my game models only watch. In these two simple test worlds the AI makes the moves itself, on tracks and rooms it has never seen."
categories: [AI Gaming]
tags: [game-ai, computer-vision, pytorch]
ai_gaming: true
episode: 4
game: CarRacing + Miniworld
finding: "Steering from the picture alone, the AI covered 58% of 10 new tracks. Driving straight covered 8%."
header:
  teaser: /assets/images/ai-gaming/play.svg
chart_alt: "CarRacing, track covered on 10 new tracks: our AI 58%, teacher 79%, straight 8%, random 5%. Miniworld, red box reached in 20 new rooms: our AI 20, random 4, always forward 1."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-carracing-play/tutorial-16x9.mp4"
captions: /assets/ai-gaming/carracing-play-en.vtt
duration: "2:03"
demo_label: CarRacing
poster: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-carracing-play/thumbnail.jpg"
---

{% include ai-gaming-note.html %}

*Real gameplay with AI-generated narration. This time nobody else drives: every steering move comes from the model.*

The SuperTuxKart and FlightGear models in this lab **watch**. They look at a picture and answer a question. Here the AI **acts**. It sees the game, chooses a move, sees the result, and chooses again. That loop is the difference between "it can tell" and "it can play".

Both games are small, free practice worlds. They do not look like the games you play. They are where I check that a model can really control something before I try a harder game.

## CarRacing: steering from pixels

[CarRacing](https://gymnasium.farama.org/environments/box2d/car_racing/) is a top-down racing game from Gymnasium. The AI sees only the picture. Fifty times a second it chooses the steering, from hard left to hard right.

It does **not** choose the speed. Gas and brake come from a simple speed rule, and the drivers I compare it with use the same rule. So this is a *hybrid* driver: the steering is learned, the speed is not.

A teacher driver showed the way first. The teacher reads the track directly, so it is not shipped. A small model then learned to steer from the picture alone.

### The final test: 10 tracks it never saw, 20 seconds each

| Driver | Track covered | On grass |
|---|---:|---:|
| **Our AI (steers from the picture)** | **58%** | **0%** |
| Driving straight | 8% | 70% |
| Random steering | 5% | 79% |
| Teacher (reads the track, not shipped) | 79% | 0% |

I wrote the pass rule before the test. The AI had to cover at least 25 points more than driving straight, at least 40% overall, and spend at most 25% of the time on grass. **Verdict: pass.**

The honest limits: it is slower than the teacher, and in 20 seconds nobody finishes a lap.

## Miniworld: find the red box

<video controls preload="none" playsinline width="100%" poster="https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-miniworld-play/thumbnail.jpg" aria-label="Miniworld tutorial">
  <source src="https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-miniworld-play/tutorial-16x9.mp4" type="video/mp4">
  <track kind="captions" label="English" srclang="en" src="{{ '/assets/ai-gaming/miniworld-play-en.vtt' | relative_url }}" default>
</video>

[Open the Miniworld video (1:56)](https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-miniworld-play/tutorial-16x9.mp4)

[Miniworld](https://github.com/Farama-Foundation/Miniworld) puts you in a 3D room with a red box. The AI sees the room in first person, like you would.

The model answers one question before every move: where is the red box? **Left, ahead, right, or not visible.** A fixed rule, written before any test, turns that answer into a move. Turn toward the box. Walk when it is ahead. Turn to search when it is not visible. Another hybrid: the "where is it?" answer is learned, the moves are not.

| Player | Reached the box | Mean steps |
|---|---:|---:|
| **Our AI** | **20 / 20** | **34** |
| Random moves | 4 / 20 | 164 |
| Always forward | 1 / 20 | 171 |

The pass rule: at least 40 points better than the best simple player, and at least 70% of the rooms. **Verdict: pass.** The honest limit: this is one room. The harder world with four rooms was not tested.

## Why you can trust the footage

A lucky run is easy to film. So the videos follow three rules:

- **New places only.** The filmed track (305) and rooms were not used in training.
- **The filmed run is the tested run.** The video was recorded again from the saved model and checked against the test log. The filmed decisions and scores match what the test logged.
- **Baselines are labeled.** Driving straight, random moves and the teacher are never shown as our model.

The voice in both videos is AI-generated, and the videos say so.

## Your turn

Pause the CarRacing video before a bend. Would you steer now, or wait? Then watch what the model chose. In Miniworld, guess "left, ahead, right or not visible" before the panel shows the answer.

[CarRacing model card and test](https://huggingface.co/ruslanmv/autoteach-carracing-play) · [Miniworld model card and test](https://huggingface.co/ruslanmv/autoteach-miniworld-play) · [More videos in the BOT-MMORPG-AI Game Library](https://ruslanmv.com/BOT-MMORPG-AI/games.html)

Credits: CarRacing-v3 from Gymnasium (Farama Foundation, MIT licence). Miniworld by the Farama Foundation (Apache-2.0).

Want to see a model that only watches, and is sometimes 100% sure and wrong? [Start with the SuperTuxKart experiment]({{ '/blog/supertuxkart-confidence' | relative_url }}).
