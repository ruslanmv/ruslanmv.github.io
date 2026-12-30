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
  caption: "See, decide, act, and see the result: the loop that turns a model into a player."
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

### How the Driver Works

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-21-ai-really-plays/model-carracing-mobile.svg"><img src="/assets/images/posts/2026-12-21-ai-really-plays/model-carracing.svg" alt="Playing: the top-down picture is resized to 96 by 84, MobileNetV3 picks one of five steering classes, and the car steers while a fixed speed rule handles gas and brake, 50 times a second in a closed loop. Training: a teacher that reads the track labels 13,040 frames with its steering, 6 epochs, held-out macro F1 0.80; test by driving 10 new tracks." style="width:100%"></picture>
  <figcaption>A student learns from a teacher that can see more than it can. Only the student, which uses pixels alone, is shipped.</figcaption>
</figure>

This is **imitation learning**, also called *behaviour cloning*: instead of rewarding the AI for good driving, you show it a good driver and ask it to copy. The teacher here has an unfair advantage, because it reads the track layout directly. That's fine for teaching, but you can't ship it, since a real player only has the screen. So a **student** learns to copy the teacher's steering from the picture alone. People call this setup a *privileged teacher*.

A few modelling choices worth knowing:

- **Steering as classes.** Rather than predicting an exact steering angle, the student picks one of **five** classes: hard left, left, straight, right or hard right. Classification is easier to train and to check than regression.
- **Tiny input.** The picture is shrunk to **96 × 84 pixels**. That's plenty for a top-down track and keeps the model fast enough for **50 decisions a second**.
- **The data.** **13,040 labelled frames**, 6 epochs of training. On held-out driving, the student matched the teacher's choice with **0.80 macro F1**; always guessing the most common class scores 0.09.
- **The catch with copying.** A copier only ever sees situations the teacher got into. Once the student drifts off the teacher's line, it's somewhere it was never shown. That's why I test by **really driving**, in a closed loop, rather than by scoring still frames.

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

### How the Explorer Works

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-21-ai-really-plays/model-miniworld-mobile.svg"><img src="/assets/images/posts/2026-12-21-ai-really-plays/model-miniworld.svg" alt="Playing: the first-person view is resized to 160 by 120, MobileNetV3 says where the red box is, left, ahead, right or not visible, and a move rule turns toward it, walks, or searches, in a closed loop. Training: 1,350 frames labelled from the box's true position, 6 epochs, held-out macro F1 1.0; test in 20 new rooms." style="width:100%"></picture>
  <figcaption>The model answers "where is the box?"; a fixed rule decides how to move.</figcaption>
</figure>

Same family of model, different question. The view is shrunk to **160 × 120 pixels**, and the simulator knows where the box really is, so **1,350 frames** were labelled automatically. On held-out pictures, the model scored a perfect **1.0 macro F1**, which tells you this is an easy perception task in a simple room. The interesting part is whether that turns into good *behaviour* when it has to move.

| Player | Reached the box | Average steps |
|---|---:|---:|
| **Our AI** | **20 / 20** | **34** |
| Random moves | 4 / 20 | 164 |
| Always forward | 1 / 20 | 171 |

The pass rule asked for at least 40 points better than the best simple player and at least 70% of the rooms. **It passed**, in a fraction of the steps.

## How Old Is This Technology?

Here's something people are often surprised by. The network inside both players, **MobileNetV3**, was published in **2019**. In AI years that's ancient. So why am I still using it at the end of 2026?

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-21-ai-really-plays/tech-timeline-mobile.svg"><img src="/assets/images/posts/2026-12-21-ai-really-plays/tech-timeline.svg" alt="Publication years: LSTM 1997, causal TCN 2018, MobileNetV3 2019 (in use), EfficientNet 2019, Vision Transformer 2020, Mamba 2023, MobileNetV4 2024 (being benchmarked), Mamba-2 2024." style="width:100%"></picture>
  <figcaption>The ideas behind today's players, and the ones I'm testing next. Years are when the research papers came out.</figcaption>
</figure>

Because for an AI that plays **alongside** a game, on the same computer, the year a paper came out matters much less than four boring things: **low CPU use**, **low memory**, **predictable speed**, and accuracy that holds up on new levels. MobileNetV3 was designed for phones, and it's still very good at exactly that. It's mature technology, not outdated technology.

Newer isn't automatically better here. Vision Transformers and sequence models like Mamba are brilliant, but they shine with big data and strong hardware. On a laptop CPU, deciding many times a second next to a running game, the cost can outweigh the gain. That's a guess until it's measured, so measuring it is the next step.

## What I'm Testing Next

Today's players see **one frame at a time**. They have no memory: a car drifting left looks the same as a car turning left on purpose. The obvious fix is to give the model a short memory of the last few frames.

There are two classic ways to do that. An **LSTM** (from 1997) reads frames one after another and carries a hidden state forward. A **causal temporal convolutional network**, or TCN (its modern form is from 2018), looks back over a fixed window of recent frames using convolutions, and "causal" means it never peeks at the future. TCNs are often simpler and faster to run.

So the next benchmark, on CarRacing, puts four players head to head. They're trained from scratch on the same **34,391 pictures**, then judged by **driving 20 new tracks**:

| Player | Picture network | Memory |
|---|---|---|
| A (today's design) | MobileNetV3-Small | none: one frame |
| B | MobileNetV3-Small | causal TCN (looks back 15 frames) |
| C | MobileNetV3-Small | LSTM |
| D | MobileNetV4-Conv-Small (2024) | causal TCN |

I wrote the rules before training anything, the same way I do for every test here. Memory only "wins" if it covers at least **5 points** more of the track than the one-frame player. MobileNetV4 only replaces MobileNetV3 if it gains at least **3 points** without being more than 20% slower. Otherwise the simpler, faster model stays. The results go up whatever they are; they're not in yet.

One small engineering win is already measured. A memory model doesn't need to re-read every old frame each time. It can keep the features it already computed and only process the newest frame. In a quick CPU probe (two threads, random weights, synthetic frames, so a speed test only, not a gameplay result), reusing those cached features cut the median time per decision from **210.49 ms** to **44.19 ms**, with identical outputs.

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-21-ai-really-plays/chart-cache-latency-mobile.svg"><img src="/assets/images/posts/2026-12-21-ai-really-plays/chart-cache-latency.svg" alt="Median time per decision on a CPU with two threads: 210.49 ms when every frame is re-read, 44.19 ms when cached features are reused." style="width:100%"></picture>
  <figcaption>Reusing features cut the median time per decision by 79%. Random weights and synthetic frames: a speed test, not a gameplay result.</figcaption>
</figure>

Memory is the other quiet constraint. Game frames are big once they're turned into numbers: a single float32 batch of 480 × 270 colour frames grows in a straight line with batch size, and the whole 9,000-frame recording would need **13.04 GiB** in one piece. So the training code converts frames in small batches instead of all at once.

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-21-ai-really-plays/chart-batch-memory-mobile.svg"><img src="/assets/images/posts/2026-12-21-ai-really-plays/chart-batch-memory.svg" alt="Memory for one float32 batch of 480 by 270 RGB frames: 11.9 MiB for 8 frames, 23.7 for 16, 47.5 for 32 and 94.9 for 64." style="width:100%"></picture>
  <figcaption>Memory for one batch of frames, before any other part of the program. Small batches keep training possible on an ordinary PC.</figcaption>
</figure>

## Where This Fits

BOT-MMORPG-AI is older than these two players. It started in 2021 as a bot that learned from recorded gameplay, went quiet for two years, and came back this year as a desktop app with the AutoTeach pipeline that trained every model in this lab.

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-21-ai-really-plays/chart-project-history-mobile.svg"><img src="/assets/images/posts/2026-12-21-ai-really-plays/chart-project-history.svg" alt="Commits per year, merges included: 37 in 2021 (first commits), 106 in 2022 (training notebooks), none in 2023 and 2024, 13 in 2025 (launcher), 170 in 2026 (AutoTeach and the 1.0 app)." style="width:100%"></picture>
  <figcaption>Commits per year in BOT-MMORPG-AI's history, merges included. Commit counts measure activity, not quality: the tests above do that.</figcaption>
</figure>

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

Pause the CarRacing video just before a bend. Would you steer now, or wait? Then watch what the model chose. In Miniworld, say "left, ahead, right or not visible" out loud before the panel shows its answer. It's harder than it looks. Both players come from [BOT-MMORPG-AI, my free app for making your own game AI](https://ruslanmv.com/BOT-MMORPG-AI/).

[CarRacing model card and test](https://huggingface.co/ruslanmv/autoteach-carracing-play) · [Miniworld model card and test](https://huggingface.co/ruslanmv/autoteach-miniworld-play) · [More videos in the BOT-MMORPG-AI Game Library](https://ruslanmv.com/BOT-MMORPG-AI/games.html) · [See all the experiments in the AI Gaming Lab]({{ '/ai-gaming/' | relative_url }})

Credits: CarRacing-v3 from Gymnasium (Farama Foundation, MIT licence). Miniworld by the Farama Foundation (Apache-2.0).

*New to the series? [Start with the SuperTuxKart model that was 100% sure and wrong]({{ '/blog/supertuxkart-confidence' | relative_url }}).*
