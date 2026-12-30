---
title: "Can a Picture Keep a Plane Level in FlightGear?"
excerpt: "I hit a small plane with gusts every eight seconds and let an AI fly it using nothing but the picture on the screen. It kept the wings level 57% of the time. Leave the controls alone, and that drops to 6%."
description: "A small vision model flies a plane in FlightGear by looking at the screen and deciding which way to roll. Tested against gusts at three airports it never trained on, next to a hands-off plane and a classical controller that knows the exact angle. The results, the one-minute test, and why the simpler controller still won."
categories: [AI Gaming]
tags: [game-ai, computer-vision, simulation]
ai_gaming: true
episode: 2
game: FlightGear
finding: "A model looking at the screen kept the wings near level for 57% of the test time."
header:
  image: /assets/images/posts/2026-12-20-flightgear-level-flight/banner.jpg
  teaser: /assets/images/posts/2026-12-20-flightgear-level-flight/teaser.jpg
  caption: "The screen goes in, the network decides which way the plane leans, and the ailerons answer."
lab_teaser: /assets/images/ai-gaming/flight.svg
chart_alt: "Time within ten degrees of level across nine runs per controller. Classical 62.1%, vision AI 57.0%, hands off 5.6%."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/575ef419d0a421036f89c1236c2cef9499f0ac96/tutorials/autoteach-flightgear-play/tutorial-16x9.mp4"
poster: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/575ef419d0a421036f89c1236c2cef9499f0ac96/tutorials/autoteach-flightgear-play/thumbnail.jpg"
captions: /assets/ai-gaming/flightgear-play-en.vtt
duration: "2:16"
demo_label: FlightGear
---

Picture yourself watching a small plane from just behind its tail. The left wing dips. You know which way to push the stick. The hard part is how long to hold it. Hold a moment too long, and now the right wing is dropping.

That's the exact problem I gave a small AI in FlightGear, the free flight simulator. No instruments, no numbers: just the picture on the screen, and one decision, over and over.

Here's the plan: watch it fly first, then see how I made the test tough and fair, the scores at three airports it had never seen, and the honest reason a much simpler controller still beat it.

Model: [huggingface.co/ruslanmv/autoteach-flightgear-play](https://huggingface.co/ruslanmv/autoteach-flightgear-play) · FlightGear is free and open source at [flightgear.org](https://www.flightgear.org/)

## Watch It Fly

{% include ai-gaming-note.html %}

*Real FlightGear footage with an AI-generated voice. Every aileron move comes from the model, except during the gusts that push the plane over.*

## How the Model Works

The pilot is two small parts working together: a model that **sees** and a rule that **acts**.

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-20-flightgear-level-flight/model-pipeline-mobile.svg"><img src="/assets/images/posts/2026-12-20-flightgear-level-flight/model-pipeline.svg" alt="Playing: the screen is resized to 224 by 126, MobileNetV3 gives three scores, bank left, level or bank right, and a control rule turns the answer into aileron input; the plane moves and the next screen shows the result, about once a second. A height-hold rule moves the elevator. Training: 790 frames labelled from the simulator's true roll angle, 6 epochs, held-out macro F1 0.995; test by flying 9 one-minute flights at 3 new airports." style="width:100%"></picture>
  <figcaption>A vision model that sees, a fixed rule that acts, and a closed loop between them and the simulator.</figcaption>
</figure>

**Seeing: a MobileNetV3 classifier.** It's the same small convolutional network I use in the other experiments. The screen is shrunk to **224 × 126 pixels** and the model answers one question: is the plane **banking left**, **level**, or **banking right**?

**The labels come from the simulator.** FlightGear knows the plane's true roll angle at every moment, so each saved frame is tagged automatically: tilted left, roughly level, or tilted right. That gave **790 labelled frames**. Training was short: **6 epochs**, batch size **32**, learning rate **0.001**.

**Acting: a fixed rule.** The model's answer becomes aileron input through a rule I wrote: banking left, roll right; banking right, roll left; level, hold. A separate height-hold rule keeps the altitude steady, and every pilot in the test gets that same rule, so the comparison is only about rolling. This split between *perception* (learned) and *control* (rules) is common in robotics, because each half can be tested on its own.

**A closed loop.** Every correction changes what the plane does, which changes the next picture the model sees. The AI makes a decision about once a second.

Here's the lesson that surprised me most. On held-out pictures, the classifier scored **0.995 macro F1**, almost perfect (always guessing the most common answer scores 0.23). But a near-perfect score on still pictures doesn't mean near-perfect flying. In the air, small errors and delays add up from one decision to the next. That's why the only score I trust is the one from **really flying**.

## A Windy Minute

To make it fair and hard, I didn't just let the plane cruise.

Every **eight seconds** the simulator shoved the plane into a bank for **two seconds**. Each controller faced exactly the same sequence of left and right shoves in a given run. And I counted **every second**, including the ones where the gust was actively pushing the plane over, so nobody gets a free pass.

The score is simple: how much of the minute the wings stayed within **10 degrees of level**. I flew three runs at each of three airports the model had never trained on, against two comparisons:

- **Hands off:** nobody touches the controls.
- **Exact-angle controller:** a classical controller that reads the simulator's true roll angle.

| Airport | Hands off | Vision AI | Exact-angle controller |
|---|---:|---:|---:|
| KSQL | 5.3% | 57.3% | 63.7% |
| KHWD | 6.2% | 55.5% | 62.9% |
| KNUQ | 5.2% | 58.2% | 59.6% |
| **Mean** | **5.6%** | **57.0%** | **62.1%** |

In plain terms: in a windy minute, the AI kept the wings level for about **34 seconds**, the classical controller for about **37**, and a plane left alone for just over **3**.

## Why the Simpler Controller Still Won

The classical controller knows the exact angle, so it can ease off as the plane gets close to level. The AI only knows "banking left", and it gives that same answer for a small tilt and a steep bank. My best guess is that it sometimes holds the correction too long and rolls past level.

That's a guess, not a result. The way to check it is to count how often each controller crosses level and overshoots the other way. If I'm right, a smoother rule should cut those crossings without making recovery slower. That's the next experiment.

## How I Tested It

- **New airports only.** KSQL, KHWD and KNUQ weren't used in training.
- **Same gusts for everyone.** Each controller got the identical sequence of shoves in a given run.
- **Pass rule written first.** The rule was fixed before the test, and the [flight test protocol](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/g03-flightgear-pilot.md) records it.
- **Nothing hidden.** One KNUQ run was interrupted when the container restarted; it was flown again, and the protocol says so.

## Limitations

- **Wing-levelling only.** Takeoff, landing and navigation weren't part of this test.
- **Three answers, not an angle.** The model can't tell a small tilt from a steep bank, which probably costs it the last few points.
- **Altitude isn't learned.** The height hold is a simple shared rule, not AI.
- **It's a simulator.** Real wind and real aircraft are a different world.

## Try It

FlightGear is free, so you can watch the exact same kind of flight yourself. This AI is part of [BOT-MMORPG-AI, my free app for making your own game AI](https://ruslanmv.com/BOT-MMORPG-AI/). Pause the video above just after a gust. Would you roll now, or wait a moment? Then watch what the model chose.

[Read the model card](https://huggingface.co/ruslanmv/autoteach-flightgear-play) · [Read the flight test and pass rule](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/g03-flightgear-pilot.md) · [Watch the earlier banking classifier tutorial (2:20)](https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-flightgear-bank/tutorial-16x9.mp4) · [See all the experiments in the AI Gaming Lab]({{ '/ai-gaming/' | relative_url }})

*Next in this series: [my StarCraft II bot won all 48 test matches, and the one game that changed how it searches]({{ '/blog/skyfleet-starcraft-ii' | relative_url }}).*
