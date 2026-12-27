# balrog-agent

An LLM agent for [BALROG](https://balrogai.com), a benchmark of six text games: BabyAI, Baba Is You, TextWorld, Crafter, MiniHack and NetHack. The model reads the text of the game and answers with a short plan. Tools written for each game carry the plan out.

**With GPT-6.3 Astra it scored 74.51 ± 1.77 over all 255 episodes on 2026-12-26.** The best entry on BALROG's LLM leaderboard that day, a model playing with BALROG's own plain agent and no game tools, had 68.3 ± 2.0. We ran it ourselves with BALROG's own `eval.py`. It has been [sent to the BALROG team](https://github.com/balrog-ai/experiments/pull/24) and is not on their board yet.

**This is an agent score, not a model score.** Some of the tools are strong on their own, so here is the same code with a fixed script in the model's place:

| Game | Episodes | GPT-6.3 Astra | Fixed script, no model |
|---|---:|---:|---:|
| BabyAI | 50 | 100.00 ± 0.00 | 8.00 ± 3.84 |
| Baba Is You | 120 | 98.33 ± 1.17 | 94.17 ± 2.14 |
| TextWorld | 30 | 73.33 ± 8.07 | 68.63 ± 7.67 |
| Crafter | 10 | 77.27 ± 2.87 | 65.91 ± 4.51 |
| MiniHack | 40 | 90.00 ± 4.74 | 85.00 ± 5.65 |
| NetHack | 5 | 8.11 ± 3.99 | 3.58 ± 1.38 |
| **Average** | **255** | **74.51 ± 1.77** | **54.21 ± 1.92** |

- About 15 of the 20 points between the two averages come from BabyAI, where the only tool is a list of actions and the script moves at random.
- In Crafter, BALROG's own `naive` agent plays the first 170 steps, with the same model and none of our tools. That part earned 62 of the 77 points.
- In Baba Is You, TextWorld, MiniHack and NetHack the model's lead over the script is less than two standard errors.
- The 30 TextWorld episodes cover only about 5 different games, because of how BALROG hands them to its workers. The real uncertainty is larger than the ± shows.
- NetHack is five games, and 8.1 is below the best entry on the board (13.2).

## Two versions

| Version | Model | Score | Get it |
|---|---|---:|---|
| `gpt-6.3-astra-entry`, the same as `main` when it was published | GPT-6.3 Astra, low reasoning effort | 74.51 ± 1.77 | `git checkout gpt-6.3-astra-entry` |
| `grok-4.6-entry` | Grok 4.6, low reasoning effort | 72.84 ± 1.93 | `git checkout grok-4.6-entry` |

The difference between them is within noise. `git diff grok-4.6-entry gpt-6.3-astra-entry` shows what changed.

**What differs from the code that played:** one file of the agent, `hov_agent/llm.py`. Our runs reached GPT-6.3 Astra on a ChatGPT subscription and Grok 4.6 on Azure. This version uses ordinary API keys and sends the same text. The run script is also simpler. The tests of the model client were changed to match. The rest of the agent is byte for byte what played.

## Run it

1. Install BALROG as [its README](https://github.com/balrog-ai/BALROG#installation) says, and run `balrog-post-install` inside the BALROG folder, so that `tw_games` ends up there. On a bare Ubuntu 24.04 we also needed `apt install libgl1` and `pip install pillow==11.1.0`.
2. Get this repo and set a key. It needs no packages of its own.
   ```bash
   git clone https://github.com/StartupBros-com/balrog-agent && cd balrog-agent
   export OPENAI_API_KEY=...      # XAI_API_KEY for grok-4.6, GEMINI_API_KEY for gemini-3.8-flash
   export BALROG=/path/to/BALROG  # its Python environment must be active
   ```
3. Test the set-up without a model, then with one. Each plays one episode per task, 58 in all.
   ```bash
   SMOKE=1 ./final.sh none
   SMOKE=1 ./final.sh gpt-6.3-astra
   ```
4. Play the full run, or a part of it. The options after the reasoning effort go to BALROG's `eval.py`.
   ```bash
   ./final.sh gpt-6.3-astra
   ./final.sh gpt-6.3-astra low envs.names=nle-minihack eval.num_episodes.nle=2
   ```

To repeat the Grok entry, run `git checkout grok-4.6-entry` first and then `./final.sh grok-4.6`. Grok on `main` is a different agent.

A full run made 2,641 model calls, 4.72M tokens in and 0.10M out: about $42 at OpenAI's list price. Ours took 16 minutes on a laptop with 16 games at a time and a limit of 5 GB of memory. With less memory, set `WORKERS` lower. `CAP` stops the calls at a number of dollars, 150 unless you set it. The meter is an estimate, so set a limit with the vendor too.

`final.sh` plays in a clean copy of BALROG at `b7afe79`, the commit we were scored on, and leaves your own copy alone. At the end `check_run.py` works out the averages again from the episode files. It prints `OK` only if every episode is there, none crashed or was resumed, and the model really played (or, with `none`, was never called). After a part of a run it says `NOT A RESULT` and lists what is missing.

We have not made a full run through OpenAI's own API or xAI's. The model is the same, but expect a new run to land a few points higher or lower anyway: NetHack is a sixth of the score and only five games.

## How it works

[`hov_agent/agent.py`](hov_agent/agent.py) is one loop for all six games. The model sees the game's text, a map or summary kept from earlier observations, its own notes, and what its last tools did. It answers with a plan of tool calls. A tool turns into single game actions, and the model is asked again when the plan ends, a tool fails or something important changes.

| Game | What the tools do |
|---|---|
| [BabyAI](hov_agent/games/babyai.py) | Send a list of actions, nothing more |
| [Baba Is You](hov_agent/games/babaisai.py) | Search for moves on a copy of the level rebuilt from the text. The model picks which rule to make or break |
| [TextWorld](hov_agent/games/textworld.py) | Keep a map of rooms and doors, explore, fetch, cook |
| [Crafter](hov_agent/games/crafter.py) | From step 170: keep a map, gather, craft, hunt, build shelters, grow the sapling |
| [MiniHack](hov_agent/games/minihack.py) | Keep a map, explore, fight, search, use items. A [search planner](hov_agent/games/minihack_boxoban.py) solves the Boxoban levels |
| [NetHack](hov_agent/games/nethack.py) | Keep a map of each level, descend, explore, fight, rest, eat, pray, use items |

While playing, it reads only the text observation: no images, hidden game state or seeds. It has no maps of particular levels, and nothing is remembered between episodes.

**What it knows beforehand.** The prompts and tools hold general knowledge of the games, and some things we learned from BALROG's source and from practice: how NetHack progress is scored, action limits, rules such as Crafter's day length, and help aimed at the two MiniHack Quest levels. The full list is in the README of [each entry](https://github.com/balrog-ai/experiments/pull/24/files), with every full run we made.

## Tests

`python -m pytest -q test_guards.py` checks the run checker, the spend cap, the model client and the hand-over in Crafter. It needs pytest and no BALROG.

## Licence

MIT, the same as BALROG.
