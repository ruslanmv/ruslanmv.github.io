---
title: "AI Gaming Lab"
layout: ai-gaming
permalink: /ai-gaming/
canonical_url: https://ruslanmv.com/ai-gaming/
sitemap: true
description: "Watch small AIs play StarCraft II, fly a plane, race karts and win football matches, with sound, right on the page. Every result honestly tested on levels they had never seen."
excerpt: "Game experiments with real results, source code and models you can try."
lead: "I build small AIs that watch and play real games, then test them on levels they've never seen. Pick a game and watch."
# The page plays these videos in place, with sound, when a game is clicked (owner, 2026-12-29). At most 10, the most
# impressive first; the full list is the Game Library. Videos: public BOT-MMORPG-AI video dataset, pinned to one commit.
# Every score and limit is quoted from the model card or the Game Library entry. Pictures: assets/images/ai-gaming/stage/<id>.jpg
# (1280 px) and <id>-s.jpg (480 px), without text. Captions: assets/ai-gaming/stage-<id>-en.vtt (must be on this site).
video_base: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/2c9314dafc9085631eaa03af98ec3b9a1ffd8e7f/tutorials/"
model_base: "https://huggingface.co/ruslanmv/autoteach-"
library: "https://ruslanmv.com/BOT-MMORPG-AI/games.html"
featured:
  - id: starcraft
    kind: bots
    game: "StarCraft II"
    title: "Can My AI Outsmart a StarCraft Bot?"
    folder: bot-starcraft2
    length: "2:21"
    score: "24 of 24 won vs Hard"
    what: "My hand-written bot plays a whole match against the game's own AI."
    bars:
      - { label: "Won against Hard", value: "24 of 24", percent: 100 }
      - { label: "Won against Very Hard", value: "19 of 24", percent: 79 }
    catch: "The next level up, Harder, needed 17 wins in the same round. It got 16, so that round failed."
    model: starcraft2-bot
    story: /blog/skyfleet-starcraft-ii
  - id: football
    kind: plays
    game: "Football"
    title: "Can a Neural Network Learn Football?"
    folder: autoteach-gfootball-neural
    length: "2:39"
    score: "19 of 20 won on easy"
    what: "A neural network runs, passes and shoots in full matches against the game's own team."
    bars:
      - { label: "Won on easy", value: "19 of 20", percent: 95 }
      - { label: "Won on medium", value: "14 of 20", percent: 70 }
      - { label: "Won on hard", value: "10 of 20", percent: 50 }
    catch: "It reads the players' positions, not the picture, and controls only the player nearest the ball."
    model: gfootball-neural
  - id: robots
    kind: bots
    game: "Beyond All Reason"
    title: "Can AI Command a Robot Army?"
    folder: bot-beyond-all-reason
    length: "1:58"
    score: "13 of 20 wars won"
    what: "My bot builds a base, then sends its bombers at the enemy commander."
    bars:
      - { label: "Wars won", value: "13 of 20", percent: 65 }
      - { label: "Its first version", value: "2 of 20", percent: 10 }
    catch: "One map and one rival level. It lost all six practice wars against the hard AI."
    model: bar-tank-commander
  - id: torcs
    kind: plays
    game: "TORCS"
    title: "It Won Almost Everywhere. It Still Failed."
    folder: autoteach-torcs
    length: "2:23"
    score: "26 of 27 tracks"
    what: "This racing driver started knowing nothing and learned by driving."
    bars:
      - { label: "Beat 3 of the game's 4 drivers", value: "26 of 27", percent: 96 }
      - { label: "Finished the race", value: "27 of 27", percent: 100 }
    catch: "Two crashes on one track cost it the test, which asked for all 27. So there is no download."
  - id: kart
    kind: plays
    game: "SuperTuxKart"
    title: "Can AI Drive a Lap It Never Saw?"
    folder: autoteach-supertuxkart-play
    length: "2:06"
    score: "67% of each new lap"
    what: "It looks at the screen and the minimap, and steers the kart by itself."
    bars:
      - { label: "My AI, average lap driven", value: "67%", percent: 67 }
      - { label: "Just driving straight", value: "19%", percent: 19 }
    catch: "It reached the finish line on only 3 of the 6 new tracks."
    model: supertuxkart-play
  - id: aliens
    kind: bots
    game: "Zero-K"
    title: "Can AI Survive an Alien Invasion?"
    folder: bot-zero-k
    length: "1:55"
    score: "6 of 10 games survived"
    what: "Aliens attack in waves. My bot builds guns and robots, and has to hold on for 30 minutes."
    bars:
      - { label: "My bot survived", value: "6 of 10", percent: 60 }
      - { label: "The game's own AI", value: "1 of 10", percent: 10 }
    catch: "It needed 6 and got exactly 6. Four bases fell, one after about nine minutes."
  - id: plane
    kind: plays
    game: "FlightGear"
    title: "Can AI Learn to Fly a Plane?"
    folder: autoteach-flightgear-play
    length: "2:16"
    score: "57% wings level"
    what: "Gusts push the plane over. The AI looks at the screen and rolls it back."
    bars:
      - { label: "My AI, time with wings level", value: "57%", percent: 57 }
      - { label: "Hands off", value: "6%", percent: 6 }
    catch: "It flies the wings, not the whole plane, and stays a little below a real autopilot (62%)."
    model: flightgear-play
    story: /blog/flightgear-level-flight
  - id: shooter
    kind: plays
    game: "Luanti shooter"
    title: "Can AI Tell Friend From Enemy?"
    folder: autoteach-luanti-shooter
    length: "2:40"
    score: "11 of 20 games"
    what: "Both teams look alike. Only the sleeves differ, and it must never shoot a friend."
    bars:
      - { label: "Games with an enemy down", value: "11 of 20", percent: 55 }
      - { label: "Random player", value: "0 of 20", percent: 0 }
    catch: "It needed 14, so it did not pass. But it never hit a friend, not even once."
  - id: arena
    kind: watches
    game: "Xonotic"
    title: "Why Was This AI 100% Sure and Wrong?"
    folder: autoteach-xonotic-arena
    length: "2:37"
    score: "64% right"
    what: "It watches a fast shooter and says which of five arenas the match is in."
    bars:
      - { label: "My AI, in 5 new matches", value: "64%", percent: 64 }
    catch: "Grey metal walls fool it, even when it says it is sure."
    model: xonotic-arena
  - id: ancient
    kind: bots
    game: "0 A.D."
    title: "Can AI Play 0 A.D.?"
    folder: bot-0ad
    length: "1:34"
    score: "2 of 10 fights won"
    what: "A small army aims at the weakest enemy and pulls hurt soldiers back."
    bars:
      - { label: "My bot, fights won", value: "2 of 10", percent: 20 }
      - { label: "Standing still", value: "0 of 10", percent: 0 }
    catch: "Still a beginner: on average it loses a few more soldiers than it beats."
    model: 0ad-bot
filters:
  - { id: all, label: "All", one: "" }
  - { id: plays, label: "The AI plays", one: "The AI plays" }
  - { id: watches, label: "The AI watches", one: "The AI watches" }
  - { id: bots, label: "Bot games", one: "Bot game" }
method:
  - rule: "The bar is set first"
    text: "The score a model must reach is written down before the final test."
  - rule: "New places only"
    text: "Final tests use tracks, maps, rooms and matches the model never trained on."
  - rule: "Simple rivals"
    text: "Results sit next to something simple, like driving straight or guessing."
  - rule: "Misses stay in"
    text: "Failed rounds and confident mistakes are shown and named."
stories:
  - { url: /blog/ai-really-plays, image: play, title: "When the AI Really Plays", text: "CarRacing and Miniworld: nobody helps, the AI makes every move." }
  - { url: /blog/skyfleet-starcraft-ii, image: skyfleet, title: "My StarCraft II Bot Won All 48 Test Matches", text: "And the hidden building that fooled it first." }
  - { url: /blog/supertuxkart-confidence, image: kart, title: "My SuperTuxKart AI Was 100% Sure, and Wrong", text: "What confidence really means." }
  - { url: /blog/flightgear-level-flight, image: flight, title: "Can a Picture Keep a Plane Level?", text: "A gust every eight seconds, and only the screen to go by." }
steps:
  - { name: "Show it.", text: "Play a free game while the app records you." }
  - { name: "Train it.", text: "Your PC learns from your play. No code." }
  - { name: "Test it.", text: "See an honest score before it plays." }
engineer:
  - title: "Seeing: a MobileNetV3 classifier"
    text: "PyTorch, depthwise separable convolutions, a softmax over a few answers. Frames shrunk to 224 × 126 px (96 × 84 for CarRacing). Labels come from the simulator's own state."
  - title: "Acting: teacher to student"
    text: "CarRacing: a pixels-only student copies a teacher that sees more. Five steering classes, 50 decisions a second, 13,040 frames, 6 epochs, 0.80 macro F1 on held-out driving."
  - title: "Evaluation: rules first"
    text: "Pass rule written before the final test, new seeds and maps, a simple baseline. Each model card links its weights and protocol."
---
