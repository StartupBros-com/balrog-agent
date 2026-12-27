# balrog-agent

The agent behind our first [BALROG](https://balrogai.com) entry: Grok 4.6 playing six text games through tools written for each game. It scored 72.84 ± 1.93 over all 255 episodes on 2026-12-25. The same tools with a fixed script and no model scored 55.31 ± 1.94.

This is the older of two versions. The [`main` branch](https://github.com/StartupBros-com/balrog-agent) has the newer one, and its README says how the agent works and what to install. To run this version, with BALROG installed:

```bash
export BALROG=/path/to/BALROG XAI_API_KEY=...
SMOKE=1 ./final.sh none        # one episode per task without a model, to test the set-up
./final.sh grok-4.6            # all 255 episodes: 843 model calls in our run, about $5 at list price
```
