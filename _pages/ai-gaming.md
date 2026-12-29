---
title: "AI Gaming Lab"
layout: ai-gaming
permalink: /ai-gaming/
canonical_url: https://ruslanmv.com/ai-gaming/
sitemap: true
description: "Watch our StarCraft II bot beat the Very Hard AI in the real game, an AI drive SuperTuxKart laps it never saw, and bots win Battlesnake and Kaggle games. Every result honestly tested, with source code and models you can try."
excerpt: "Game experiments with real results, source code and models you can try."
lead: "I build small AIs that watch and play real games, then test them on levels they've never seen. Here are the results, the videos and the misses."
# The featured video is public in the BOT-MMORPG-AI video dataset, pinned to one commit.
# Results are quoted from each model card (the one source for every score). Keep at most 10 featured
# experiments here: the full catalogue lives in the BOT-MMORPG-AI Game Library (owner, 2026-12-24).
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
library: "https://ruslanmv.com/BOT-MMORPG-AI/games.html"
library_games: 41
library_pages: 4
featured:
  - kind: bots
    label: "Bot game"
    game: "StarCraft II"
    title: "Can My AI Outsmart a StarCraft Bot?"
    score: "24/24"
    what: "wins vs Hard"
    baseline: "a harder round failed (Very Hard 19 of 24)"
    store: starcraft2-bot
    cover: /assets/images/ai-gaming/covers/starcraft2-bot.jpg
  - kind: plays
    label: "The AI plays"
    game: "CarRacing"
    title: "Can AI Learn to Drive From Pixels?"
    score: "58%"
    what: "of 10 new tracks"
    baseline: "driving straight, 8%"
    store: carracing-play
    cover: /assets/images/ai-gaming/covers/carracing-play.jpg
  - kind: plays
    label: "The AI plays"
    game: "Miniworld"
    title: "Can AI Find the Red Box?"
    score: "20/20"
    what: "new rooms"
    baseline: "random moves, 4 of 20"
    store: miniworld-play
    cover: /assets/images/ai-gaming/covers/miniworld-play.jpg
  - kind: plays
    label: "The AI plays"
    game: "FlightGear"
    title: "Can AI Learn to Fly a Plane?"
    score: "57%"
    what: "wings level, 9 flights"
    baseline: "hands off, 6%"
    store: flightgear-play
    cover: /assets/images/ai-gaming/covers/flightgear-play.jpg
  - kind: watches
    label: "The AI watches"
    game: "SuperTuxKart"
    title: "Can AI See the Kart Ahead?"
    score: "72%"
    what: "right on 6 new tracks"
    baseline: "sometimes 100% sure and wrong"
    store: supertuxkart
    cover: /assets/images/ai-gaming/covers/stk.jpg
  - kind: watches
    label: "The AI watches"
    game: "FlightGear"
    title: "Can AI Tell How a Plane Is Banking?"
    score: "92%"
    what: "right at new airports"
    baseline: "always guessing, 42%"
    store: flightgear
    cover: /assets/images/ai-gaming/covers/flightgear.jpg
  - kind: watches
    label: "The AI watches"
    game: "Google Research Football"
    title: "Where Is the Ball?"
    score: "86%"
    what: "right on 3 new matches"
    baseline: "744 of 863 frames"
    store: gfootball-ball
    cover: /assets/images/ai-gaming/covers/gfootball.jpg
  - kind: bots
    label: "Bot game"
    game: "Battlesnake"
    title: "Can My AI Beat the Safe Bot?"
    score: "194/200"
    what: "wins vs the safe snake"
    baseline: "200 of 200 vs random"
    store: battlesnake-bot
    cover: /assets/images/ai-gaming/covers/battlesnake-bot.jpg
  - kind: bots
    label: "Bot game"
    game: "ConnectX"
    title: "Can My AI Beat the Negamax Bot?"
    score: "99/100"
    what: "wins vs negamax"
    baseline: "100 of 100 vs random"
    store: connectx-bot
    cover: /assets/images/ai-gaming/covers/connectx-bot.jpg
  - kind: bots
    label: "Bot game"
    game: "0 A.D."
    title: "Can AI Play 0 A.D.?"
    score: "2/10"
    what: "short fights won"
    baseline: "a narrow pass, still loses slightly more soldiers"
    store: 0ad-bot
    cover: /assets/images/ai-gaming/covers/0ad-bot.jpg
filters:
  - { id: all, label: "All" }
  - { id: plays, label: "The AI plays" }
  - { id: watches, label: "The AI watches" }
  - { id: bots, label: "Bot games" }
engineer:
  - title: "Seeing: a MobileNetV3 classifier"
    text: "PyTorch, depthwise separable convolutions, a softmax over a few answers. Frames shrunk to 224 × 126 px (96 × 84 for CarRacing). Labels come from the simulator's own state."
  - title: "Acting: teacher to student"
    text: "CarRacing: a pixels-only student copies a teacher that sees more. Five steering classes, 50 decisions a second, 13,040 frames, 6 epochs, 0.80 macro F1 on held-out driving."
  - title: "Evaluation: rules first"
    text: "Pass rule written before the final test, new seeds and maps, a simple baseline. Each model card links its weights and protocol."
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
---
