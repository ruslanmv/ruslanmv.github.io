---
title: "Can a picture keep a plane level in FlightGear?"
excerpt: "I gave three controllers the same sequence of gusts. A model looking at the screen kept up surprisingly well with a controller that knew the exact angle."
categories: [AI Gaming]
tags: [game-ai, computer-vision, simulation]
ai_gaming: true
episode: 2
game: FlightGear
finding: "A model looking at the screen kept the wings near level for 57% of the test time."
header:
  teaser: /assets/images/ai-gaming/flight.svg
chart_alt: "Time within ten degrees of level across nine runs per controller. Classical 62.1%, vision AI 57.0%, hands off 5.6%."
---

{% include ai-gaming-note.html %}

Imagine watching a plane from behind. Its left wing dips. You can tell which way to correct it, but how long should you hold the controls? Hold them a moment too long and the opposite wing starts to drop.

That is the problem I gave a small image classifier in FlightGear. It can recognize three states: left bank, level and right bank. A control rule translates its answer into aileron input. A separate rule keeps the altitude steady for everyone.

## A windy minute

Every eight seconds the simulator forced the plane into a bank for two seconds. Each controller faced the same sequence of left and right disturbances for a given run. I counted **every second**, including the ones when the gust was pushing the plane over.

The score is the fraction of a minute spent within 10 degrees of level. I ran three seeds at each of three airports the model had never trained on.

| Airport | Hands off | Vision model | Exact angle controller |
|---|---:|---:|---:|
| KSQL | 5.3% | 57.3% | 63.7% |
| KHWD | 6.2% | 55.5% | 62.9% |
| KNUQ | 5.2% | 58.2% | 59.6% |
| **Mean** | **5.6%** | **57.0%** | **62.1%** |

That works out to about **34 seconds near level** for the vision model and **37 seconds** for the classical controller. Left alone, the aircraft averaged just over three seconds. The interrupted KNUQ run was restarted after a container restart, as recorded in the protocol.

## Why the simpler controller still won

The classical controller reads the simulator's actual roll angle. It can ease off as the aircraft approaches level. A classifier that only says “banking left” gives the same answer for a small tilt and a steep bank. That makes overshooting a plausible explanation for part of the gap.

I would test that explanation by counting how often each controller crosses level and rolls too far the other way. A smoother controller should reduce those crossings without making recovery slower.

This was a simulated wing-leveling task. Takeoff, landing and navigation were outside the test.

[Read the flight test and pass criteria](https://github.com/ruslanmv/BOT-MMORPG-AI/blob/051de67aa4e28fbbe14a073b8867c46492191acb/docs/g03-flightgear-pilot.md) · [Explore the banking classifier](https://huggingface.co/ruslanmv/autoteach-flightgear-bank) · [Watch the banking classifier tutorial (2:20)](https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/autoteach-flightgear-bank/tutorial-16x9.mp4)

For a simpler visual challenge, [watch a kart detector make a confident mistake]({{ '/blog/supertuxkart-confidence' | relative_url }}).
