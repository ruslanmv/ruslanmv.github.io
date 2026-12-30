---
title: "My SuperTuxKart AI Was 100% Sure — and Wrong"
excerpt: "My kart detector looked at a race and said, with total confidence, that a rival was right in front. The game said the road was clear. Here's what that taught me about trusting an AI's confidence."
description: "A small vision model watches SuperTuxKart and calls out nearby karts. On one frame it is 100% confident and wrong. What confidence really means, the three scores I could have put on the box, and how you can test the model on your own race."
categories: [AI Gaming]
tags: [game-ai, computer-vision, pytorch]
ai_gaming: true
episode: 1
game: SuperTuxKart
finding: "At 1:27 the model calls out a nearby kart. The game disagrees. Pause and make your own call."
header:
  image: /assets/images/posts/2026-12-20-supertuxkart-confidence/banner.jpg
  teaser: /assets/images/posts/2026-12-20-supertuxkart-confidence/teaser.jpg
  caption: "A frame goes in, a small network answers one question, and out comes the answer with its confidence."
lab_teaser: /assets/images/ai-gaming/kart.svg
chart_alt: "The kart detector scored 72% correct on six new tracks."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/f4b0a238672e7004ec413094bb57b5cead0297f6/tutorials/autoteach-supertuxkart-karts/tutorial-16x9.mp4"
poster: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/f4b0a238672e7004ec413094bb57b5cead0297f6/tutorials/autoteach-supertuxkart-karts/thumbnail.jpg"
captions: /assets/ai-gaming/supertuxkart-en.vtt
duration: "2:34"
demo_label: SuperTuxKart
---

The screen said **100% sure**. The model was wrong.

I'd trained a small AI to watch SuperTuxKart and answer one simple question: is another kart close in front of me? Most of the time it did fine. Then, at 1:27 in the video below, it looked at the road, decided a rival was right there, and showed full confidence. The game's own distance check disagreed: the road was clear.

That moment is the most useful thing the model ever did for me, so this post is about it. Here's the plan: what the model actually sees, why "100% sure" doesn't mean what it sounds like, the three numbers I could have put on the box, and how you can catch it out yourself.

Model: [huggingface.co/ruslanmv/autoteach-supertuxkart-karts](https://huggingface.co/ruslanmv/autoteach-supertuxkart-karts) (free, runs on a normal PC)

## Watch It First

{% include ai-gaming-note.html %}

*Real gameplay with an AI-generated voice. The game's own driver steers. My model only watches and calls what it sees.*

Here's a little game to play with it. Pause at **1:27** and cover the prediction at the top. Would you call the road clear, or is a kart close ahead? Then keep watching until **1:37**, where there's a third kind of moment: a kart sitting in the gray zone where the game's rule deliberately gives no score at all.

## How the Model Works

If you're into modelling, this is the part for you. The whole system fits in one picture:

<figure>
  <picture><source media="(max-width: 600px)" srcset="/assets/images/posts/2026-12-20-supertuxkart-confidence/model-pipeline-mobile.svg"><img src="/assets/images/posts/2026-12-20-supertuxkart-confidence/model-pipeline.svg" alt="Playing: a game frame is resized to 224 by 126 RGB pixels and scaled to 0 to 1, MobileNetV3 turns it into two scores, kart close or clear, and the higher score is the answer with its confidence. Training: the game's record of where every kart is labels each frame, MobileNetV3 learns from the picture alone, and the test uses six new tracks." style="width:100%"></picture>
  <figcaption>One question per frame. The labels come from the game itself, so nobody had to tag pictures by hand.</figcaption>
</figure>

**It's a classifier, not a detector.** A detector (think YOLO) draws a box around every kart. This model does something much simpler: it looks at the whole frame and picks one of two labels, *kart close* or *clear*. Simple models are easier to test honestly, and they're fast.

**The network is MobileNetV3.** It's a convolutional neural network designed by Google for phones. Instead of full convolutions it uses cheaper *depthwise separable* ones, which is why it runs in about **5 ms per frame on a normal CPU**. Before the frame goes in, it's shrunk to **224 × 126 pixels** and every pixel value is divided by 255, so the numbers sit between 0 and 1.

**The labels are free.** This is my favourite trick in the whole project. SuperTuxKart knows exactly where every kart is, so a small script reads the game's state and writes the right answer next to each frame. The game's own AI drives with 7 rivals on the track, and the dataset builds itself. Nobody sat there tagging screenshots.

**Why "100% sure" can be wrong.** The last layer is a *softmax*: it turns the network's raw outputs into scores that always add up to 100%. With two answers and no "I don't know" option, the model has to put its weight somewhere, even when the picture is honestly ambiguous, like a kart half hidden by a bend. So the confidence tells you how strongly it prefers its answer **on that frame**, not how often answers like that turn out right. Measuring that second thing is a field of its own, called *calibration*, and it needs lots of new pictures with known answers.

## Which Number Would You Put on the Box?

I had three honest scores to choose from, and each one tells a different story:

**0.90 macro F1 on held-out pictures.** F1 combines precision (when it says "close", is it right?) and recall (does it catch the close karts?). *Macro* F1 averages that over both answers, so the rare answer counts as much as the common one. For comparison, a lazy model that always gives the most common answer scores 0.37. Impressive, but these pictures still come from tracks the model knows.

**72% correct on six new tracks.** This is the one I'd lead with. It asks the question that actually matters: does the model still work in places it has never seen?

**968 of 1,564 scored frames in the demo.** This one describes the one-minute clip in the video. Neighbouring frames look almost identical, so one long mistake can count dozens of times. Useful for the clip, misleading as a headline.

The lesson I took away: a big confidence number on screen and a good score on paper are two different things, and neither replaces testing on new tracks.

## How I Tested It

- **New tracks for the real score.** The 72% comes from six tracks that weren't used in training.
- **The game is the referee.** "Close" or "clear" comes from the game's own distance rule, not from me looking at pictures.
- **Mistakes stay in.** The video keeps the wrong calls in, including the one at 1:27. Cutting them out would make the model look better than it is.

## Limitations

- **It only watches.** The game's driver steers. This model answers a question; it doesn't play.
- **Two answers, no "not sure".** The model can't skip an ambiguous frame, so it will sometimes be confidently wrong.
- **Small and fast on purpose.** Tiny pictures keep it quick on a normal PC, but fine detail gets lost.

## Try It

The best way to understand a model like this is to try to fool it.

1. Get [BOT-MMORPG-AI, my free game AI app](https://ruslanmv.com/BOT-MMORPG-AI/), and open **ModelHub → Download models**.
2. Pick **SuperTuxKart** and download the kart detector.
3. Choose **Try it** and give it a screenshot from your own race. Write down your guess before you look at its answer.

Then try a frame from just around a bend. Does a half-visible kart change the answer? If you find two nearly identical frames that get opposite answers, you've found exactly the kind of case that makes the next version better.

[Read the model card](https://huggingface.co/ruslanmv/autoteach-supertuxkart-karts) · [See all the experiments in the AI Gaming Lab]({{ '/ai-gaming/' | relative_url }})

*Next in this series: [can a model that only sees the screen keep a plane level in FlightGear?]({{ '/blog/flightgear-level-flight' | relative_url }})*
