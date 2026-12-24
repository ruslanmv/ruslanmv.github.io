---
title: "AI Gaming Lab"
layout: ai-gaming
permalink: /ai-gaming/
canonical_url: https://ruslanmv.com/ai-gaming/
sitemap: true
description: "Watch our StarCraft II bot beat the Very Hard AI in the real game, an AI drive SuperTuxKart laps it never saw, and bots win Battlesnake and Kaggle games. Every result honestly tested, with source code and models you can try."
excerpt: "Game experiments with real results, source code and models you can try."
lead: "I build small AIs that watch and play real games, then test them on levels they have never seen. Here are a few of those experiments, with the results and the misses."
# The full catalogue of games and videos lives on https://ruslanmv.com/BOT-MMORPG-AI/premium.html (owner, 2026-12-24):
# this page keeps only the featured video and the write-ups. Do not add game videos here.
video_base: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/575ef419d0a421036f89c1236c2cef9499f0ac96/tutorials/"
spotlight:
  kicker: "New · Filmed in the real game"
  game: StarCraft II
  title: "Can My AI Outsmart a StarCraft Bot?"
  text: "Our bot plays a whole game against StarCraft II's Very Hard AI, filmed in the real game window and cut to its fights. The video also says what didn't go well: a harder test round failed."
  facts:
    - value: "24/24"
      label: "final test vs Hard"
    - value: "19/24"
      label: "vs Very Hard (round failed)"
    - value: "2:21"
      label: "real game footage"
  folder: bot-starcraft2
  poster: /assets/images/ai-gaming/starcraft2-real.jpg
  captions: /assets/ai-gaming/starcraft2-en.vtt
  post: /blog/skyfleet-starcraft-ii
  more: https://huggingface.co/ruslanmv/autoteach-starcraft2-bot
method:
  - rule: "Pass rules first"
    text: "The score a model must reach is written down before the final test."
  - rule: "New places only"
    text: "Final tests use tracks, maps, rooms and seeds the model never trained on."
  - rule: "Simple baselines"
    text: "Every result sits next to a dumb strategy, like driving straight or guessing."
  - rule: "Failures stay in"
    text: "Confident mistakes, slower drivers and untested worlds are shown and named."
  - rule: "The voice is AI"
    text: "Narration is an AI-generated voice, and every video says so."
questions:
  - game: StarCraft II
    question: Can the fleet pass the harder round it failed (Harder 16 of 24, 17 needed)?
  - game: FlightGear
    question: Would smaller steering corrections reduce overshoot after a gust?
  - game: SuperTuxKart
    question: Does seeing the previous frame help when a kart disappears around a bend?
  - game: FlightGear, the AI flying
    question: Can the pilot keep the wings level as often as an autopilot that reads the true roll (62%)?
  - game: StarCraft II
    question: Can a bot that learned only by watching our fleet win games on its own?
  - game: MetaDrive
    question: Can an AI drive through traffic on roads it never saw?
  - game: Beyond All Reason
    question: Can an AI command a whole robot army against the game’s own AI?
  - game: Zero-K
    question: Can an AI survive a robot invasion that keeps getting harder?
  - game: Rocket League
    question: Can an AI learn to score its first goal?
  - game: Veloren
    question: Can an AI find its way across an open world?
  - game: Dota 2
    question: Can an AI understand what is happening in a team fight?
---
