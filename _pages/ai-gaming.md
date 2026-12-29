---
title: "AI Gaming Lab"
layout: ai-gaming
permalink: /ai-gaming/
canonical_url: https://ruslanmv.com/ai-gaming/
sitemap: true
description: "Watch small AIs play StarCraft II, fly a plane, race karts and win football matches, with sound, right on the page. Every result honestly tested on levels they had never seen."
excerpt: "Game experiments with real results, source code and models you can try."
lead: "I build small AIs that watch and play real games, then test them on levels they've never seen. Pick a game and watch."
# The page plays these videos in place, with sound, when a game is clicked (owner, 2026-12-29), the most
# impressive first. The tiles are a slider: 10 per page, two pages (owner, 2026-12-30); the full list is the Game Library. Videos: public BOT-MMORPG-AI video dataset, pinned to one commit.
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
  - id: trees
    kind: plays
    game: "Luanti"
    title: "Can AI Chop Its First Tree?"
    folder: autoteach-luanti-wood
    length: "2:23"
    score: "18 of 20 new worlds"
    what: "Dropped into a new block world with empty hands, it finds a tree, walks to it and chops wood."
    bars:
      - { label: "My AI, worlds with 4 or more logs", value: "18 of 20", percent: 90 }
      - { label: "Just walking and punching", value: "1 of 20", percent: 5 }
    catch: "It got lost in a desert once and fell into a ravine once. It sees the trees by itself, but its plan is a rule I wrote."
    model: luanti-wood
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
  # Page 2 of the slider
  - id: comeback
    kind: bots
    game: "Football"
    title: "Can AI Win a Football Match From 2-1 Down?"
    folder: autoteach-gfootball-bot
    length: "2:14"
    score: "20 of 20 won on easy"
    what: "My hand-written player runs at the goal and shoots. In this match it falls behind, then wins 6 to 2."
    bars:
      - { label: "Won on easy", value: "20 of 20", percent: 100 }
      - { label: "Won on medium", value: "12 of 20", percent: 60 }
    catch: "It is a set of rules I wrote, not a neural network, and I never tested it on hard."
    model: gfootball-bot
  - id: waves
    kind: bots
    game: "Mindustry"
    title: "Can AI Hold Off 20 Waves?"
    folder: bot-mindustry
    length: "2:50"
    score: "Wave 15.8 on average"
    what: "A new enemy wave comes every minute. My bot digs copper, lays belts and builds turrets to stop it."
    bars:
      - { label: "My bot, wave reached", value: "15.8", percent: 79 }
      - { label: "Random building", value: "5.7", percent: 29 }
    catch: "Its base still fell on 4 of the 5 test maps."
    model: mindustry-bot
  - id: ahead
    kind: watches
    game: "SuperTuxKart"
    title: "Can AI See the Kart Ahead?"
    folder: autoteach-supertuxkart-karts
    length: "2:34"
    score: "72% right"
    what: "It watches the race and calls out when another kart is close ahead."
    bars:
      - { label: "My AI, on 6 new tracks", value: "72%", percent: 72 }
      - { label: "Always saying clear", value: "53%", percent: 53 }
    catch: "It can be 100% sure and still wrong. The video opens with exactly that."
    model: supertuxkart-karts
    story: /blog/supertuxkart-confidence
  - id: buses
    kind: bots
    game: "OpenTTD"
    title: "Can AI Build a Profitable Bus Line?"
    folder: bot-openttd
    length: "3:17"
    score: "9 of 10 maps"
    what: "My bot picks two towns, builds the road and runs the buses. Three game years later, I count the money."
    bars:
      - { label: "Richer than doing nothing", value: "9 of 10", percent: 90 }
      - { label: "Picking two random towns", value: "5 of 10", percent: 50 }
    catch: "On one map a long, hilly road ate all the cash."
    model: openttd-bot
  - id: space
    kind: plays
    game: "Naev"
    title: "Can AI Win 40 Space Duels in a Row?"
    folder: bot-naev
    length: "2:02"
    score: "40 of 40 duels won"
    what: "Two identical ships, one against one. My pilot practised for an hour first."
    bars:
      - { label: "With practice", value: "40 of 40", percent: 100 }
      - { label: "Without practice", value: "33 of 40", percent: 83 }
    catch: "One ship, one weapon, one rival. Against two enemies at once, the first version won 0 of 16."
  - id: maze
    kind: plays
    game: "Luanti maze"
    title: "Why Do Game AIs Get Lost?"
    folder: autoteach-luanti-maze
    length: "2:52"
    score: "19 of 20 mazes"
    what: "It walks through mazes it has never seen, draws its own map and finds a place again from one picture."
    bars:
      - { label: "With its own map", value: "19 of 20", percent: 95 }
      - { label: "Without the map", value: "6 of 20", percent: 30 }
    catch: "Only flat mazes in this one game. Hills, open land and other games were not tested."
  - id: army
    kind: bots
    game: "Battle for Wesnoth"
    title: "Can AI Pick the Right Army?"
    folder: bot-wesnoth
    length: "3:20"
    score: "61% on 6 new maps"
    what: "It sees the enemy army and picks the best answer. Then the game's own AI plays the battle."
    bars:
      - { label: "My picks, average result", value: "61%", percent: 61 }
      - { label: "Always the strongest army", value: "58%", percent: 58 }
      - { label: "A random army", value: "50%", percent: 50 }
    catch: "A narrow pass. And in the battle you see here, its army loses."
    model: wesnoth-picker
  - id: bank
    kind: watches
    game: "FlightGear"
    title: "Can AI Tell How a Plane Is Banking?"
    folder: autoteach-flightgear-bank
    length: "2:20"
    score: "92% right"
    what: "It looks at the plane from behind and says: banking left, level or banking right."
    bars:
      - { label: "My AI, at new airports", value: "92%", percent: 92 }
      - { label: "Always the same answer", value: "42%", percent: 42 }
    catch: "Gentle turns are the hard part."
    model: flightgear-bank
  - id: look
    kind: watches
    game: "Luanti"
    title: "Why Was This Luanti AI 100% Sure and Wrong?"
    folder: autoteach-luanti-look
    length: "2:38"
    score: "53% right"
    what: "It names what you are looking at in a block world: sky, water, stone, a tree."
    bars:
      - { label: "My AI, in new worlds", value: "53%", percent: 53 }
    catch: "Sky and water are easy. Trees and sand it mostly misses, even when it says it is sure."
    model: luanti-look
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
