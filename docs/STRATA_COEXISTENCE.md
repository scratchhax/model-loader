# Strata and llama.cpp on the same cards

How Strata, llama.cpp and other GPU users (ComfyUI, a TTS server) share one box. This started as a
build plan. All of it is built and in use, so this now describes what exists.

## The problem

Both engines want all the VRAM. llama.cpp holds its model until something evicts it. Strata sizes
its expert cache from whatever VRAM is free when it starts, and pins tens of gigabytes of experts
in host RAM. Starting one while the other holds the cards gives you a failed load, or worse, a
working one that is quietly slow.

There are three ways out, and all are on the Overview or the Strata card.

| | What happens | When |
| --- | --- | --- |
| **Take over** | The Engine row stops everything else on the cards, waits for the driver to release the VRAM, then starts the engine you picked | The default. One engine at a time |
| **Take over, soft** | The same, but Strata is unloaded instead of stopped. The container and page cache stay warm, so coming back takes seconds | The handover checkbox beside the Engine row |
| **Share** | Starts the engine and stops nothing | Offered only when the cards really divide: Strata pinned to some of them, llama.cpp on the rest |

**Time-share** on the Strata card automates the handover: unload after some idle seconds, refuse to
load below a set amount of free VRAM (a clear 503 instead of a crash), and stop the llama.cpp
backends just before Strata reloads. All three are off until you set them, and apply at Strata's
next start.

The router can do the hard or soft takeover too, when auto-switch is on for an engine.

## What each part does

- **Loaded and running are different things.** Strata's container can be up with no model loaded.
  The app reads `/health` and shows that as parked. `/v1/models` answers 200 either way, so it
  cannot be used to tell.
- **The fit math knows about Strata.** A card Strata is running on counts as zero capacity for
  llama.cpp. Its pinned RAM, read from the container's cgroup, comes off the host RAM budget. Any
  container labelled `ai-lab.vram-reserve-gb` has that much taken off too, even while stopped.
- **The RAM warning.** With the arena pinned and under 8 GB of RAM available, the card warns. On
  ROCm, reclaiming memory at that point can stall the GPU queues.
- **Speed** comes from Strata's `/metrics`, with its log as a fallback for old versions.
- **Open WebUI** is given Strata's own address only if its container is labelled
  `ai-lab.openwebui=1`. If Open WebUI uses the router, it does not need this.

## How settings reach Strata

Strata has two files, and the app is careful about both.

| Setting | Where it goes |
| --- | --- |
| GPU pin, model choice, tuning variables | `strata.env`, which Strata's entry point reads at every start. `app/strata_env.py` is its only writer |
| `idle_unload_s`, `min_free_vram_mib`, `before_load` | Strata's run config JSON, as top-level keys |
| Load, unload, health, metrics | HTTP to the container |

The run config belongs to Strata's own setup. The app only touches the keys it names, writes
atomically with a rolling backup, and leaves the rest alone; setup in turn keeps keys it does not
know across a re-setup. `STRATA_CONFIG_KEYS` pins extra keys the same way. The card says so while
the file on disk does not match the settings yet.

`POST /v1/vram`, Strata's way to shrink its cache while running, is NVIDIA only. On AMD the way to
give VRAM back is unload and load.

## What live testing caught

Three bugs passed every unit test and failed on real cards:

- Share never sent `share=1`, so it was a full takeover with a friendly label.
- After a share, the switch waited a minute for Strata's VRAM to drop, which is the one thing
  sharing promises will not happen.
- The one-second refresh kept re-ticking the handover checkbox.

Each had a stubbed function standing in for the part that was wrong. A change to switching or
sharing is not finished until it has been tried on the cards, at a moment when nobody is using
the engine.
