# Rapid A/B Benchmarking on Android Devices

Any agent or developer testing host (`libdmhost.so`), Turnip driver (`libvulkan_freedreno.so`), or `IR3_X_*` / `DM_*` optimizations **must** use the isolated benchmark profile runner (`devtools/bench_profile.py`) so the device's daily-driver shader cache and configuration are never invalidated or polluted.

## Why Isolation Matters

- A full pre-warmed `vk_pipeline_cache.bin` (for example, Ocarina of Time Remake's 40,629-shader `v2` cache at ~674 MB) takes ~45 minutes to compile on-device.
- **Any Mesa/Turnip commit changes `driver_uuid` (`MESA_GIT_SHA1`)**, which invalidates `vk_pipeline_cache.bin` on launch.
- Running `cp` as root onto `vk_pipeline_cache.bin` changes its owner to `root:ext_data_rw` (`0600`), making it unreadable by the app UID.
- Leaving `DM_VK_PREWARM=0`, `DM_VK_COMPUTE_FILL=0`, or `svc power stayon true` behind breaks normal gameplay (causing 200-1200 ms first-sight hitches or screen burn-in).

### Saving slow graphics builds

`DM_VK_PCACHE_GFX_MISS_SAVE=1` schedules a delayed save after a successful graphics build of at least 50 ms when the calling thread compiled a new library part. Both replay and the background draw queue participate. The save worker coalesces requests, respects the normal startup delay and checks memory pressure. `DM_VK_PCACHE_MISS_SAVE=0` disables that worker.

DK uses mode `2` with the bundled A830 driver. A partial lookup can report an application cache hit on this driver. With pipeline creation cache control, the renderer first requests each new pre-raster or fragment library with `FAIL_ON_PIPELINE_COMPILE_REQUIRED`. A hit returns the usable library immediately. Only a compile-required result triggers a second call. Devices without cache control use the mode 1 feedback path. Other profiles default to off.

To verify persistence, warm through a reproducible camera turn and leave time for the delayed save. Repeat the same inputs in the measured pass using the same isolated tag. Confirm that the second launch loads the saved cache and compare matched shader pairs and long display intervals. This checks repeat hitches. A shader encountered for the first time can still stall.

## Standard Workflow (`devtools/bench_profile.py`)

Set the target device via `devtools/device.json` or `NX2A_DEVICE` / `NX2A_PACKAGE` (on the `arch` dev host, use the `~/bin/odin-bench --game oot|dk|smo` wrapper):

```sh
# 1. Check that the device is in clean DAILY-DRIVER mode
python3 devtools/bench_profile.py status

# 2. Run an isolated A/B test (stashes daily-driver files via atomic mv, runs, restores on exit)
python3 devtools/bench_profile.py run \
  --tag fix20-exp1 \
  --driver /path/to/libvulkan_freedreno.so \
  --host /path/to/libdmhost.so \
  --gpu-freq 1100 \
  --warm-s 55 \
  --measure-s 45 \
  --cool-to 55 \
  --screenshot /tmp/exp1.png

# 3. Re-run with the already-warmed isolated bench cache for fast host/env A/B (--warm-s 0)
python3 devtools/bench_profile.py run \
  --tag fix20-exp1 \
  --host /path/to/libdmhost_v2.so \
  --gpu-freq 1100 \
  --measure-s 45 \
  --screenshot /tmp/exp2.png

# 4. Emergency manual restore if a hard device reboot interrupted a run
python3 devtools/bench_profile.py restore
```

The isolated profile sets `DM_VK_PCACHE_SAVE_DELAY_S=5` so short warm passes can save pipelines before the runner stops the app. Use `--env DM_VK_PCACHE_SAVE_DELAY_S=90` to reproduce the normal delay. Check that the measured launch actually loaded the cache and reached gameplay. Exclude loading and compilation windows from comparisons. The runner samples the clock, temperature and timings before taking the screenshot, then stops the app before transferring it.

Two independent renderer experiments are off by default. Use a warm, isolated profile with two-stage replay and keep all other overrides fixed.

* `--env DM_VK_XDRAW_PACK=1` queues only live native draw bindings. It needs the native draw path and the recorder. The recorder reconstructs the original driver ABI. Unsupported records use the regular path. Mode 2 also checks a local encode/decode against the original draw before enqueueing and reports cumulative differences and payload bytes. Use mode 1 for timing.
* `--env DM_VK_INDIRECT_LANE=1` combines eligible single indexed indirect draws with their uniform and buffer updates in one recorder command. GPU arguments stay in the original buffer. Multi-draw counts, mutable tables, tracing and unresolved bindings keep the regular path. Both options default to off.
* `--env DM_VK_DQ_CACHE_READ=1` lets producers reuse a previously acquired recorder position while the next reservation still fits in the ring. Drains always check the live position. This applies to all queued commands.

Compare matched gameplay windows with both off, each alone and both on. Check the two-stage replay line for CPU time on each thread, calls queued, producer wait time and command buffer refusals. CPU thread times overlap. Compare the frame and GPU timing lines separately. Run `python3 -m unittest discover -s tests -p test_vk_xdraw_pack.py` to check draw transport, queue wrap and full-ring contention.

In multi-set mode the renderer starts with six texture tables. With `DM_VK_RING_MAX` unset or zero, it adds one GPU table whenever every table is busy after the usual fence check and wait. It reuses completed tables first. The ring retains its peak allocation until exit. The layout tested on Odin 3 uses about 9 MiB of descriptor storage per table plus bookkeeping. A positive `DM_VK_RING_MAX` sets a limit of at least six, including limits above 48. Allocation failure or reaching a configured limit uses the existing submission-owned fallback. The one-table path is unchanged.

For a capacity sweep, run the same warmed build with `--env DM_VK_RING_MAX=0` and then with fixed limits such as 20, 40 and 48. Keep `DM_VK_RING_PATCH=0` and the presentation mode constant. Compare the highest `now` count, the cumulative `times no free set` counter and available memory. Start a fresh process each time. Compare the first camera turn separately from repeat turns and check the slow-frame log for synchronous pipeline builds.

Test `--env DM_VK_RING_PENDING=1` separately. This opt-in check can reuse the current table within one job when an unrelated texture gets its first use. It checks that pending entries still need dummy descriptors and that the first-use log names no cold entry. Changes to the visible registrations, marks, samplers, pool or fence still go through the normal update path. Check both image correctness and first-turn timing. Full shader warm-up is disabled in the isolated profile, so a recorded compute shader becoming eligible for warm-up needs separate validation.

The Vulkan shader reader now validates uniform blocks together and shares two scans of the module across all candidate bindings. Unknown or escaped pointers still require the full buffer for their binding. Run `nxnative/dm/android/tests/t_ubo_extent.c` with the host test Makefile to check constant indices, layout, aliases and pointer escapes.

To test earlier shader decompression, compare `--env DM_VK_SPV_AHEAD=0` (default) with `--env DM_VK_SPV_AHEAD=2` in fresh processes using the same driver and warmed cache. One or two background threads can decompress previously identified programs at command recording time. They receive only immutable bundle entries. Up to 64 slots hold compressed shaders’ decoded SPIR-V, with a maximum of 1 MiB per slot plus any work in progress. Larger modules, uncompressed entries and misses use the usual synchronous path. Repeated binds can reuse the same command recordings, so measure the first camera turn separately from repeat turns. Compare median, 95th percentile, worst frame and actual display gaps. Track temperature, available memory and shader warnings. A repeated control helps separate file cache effects from changes to the renderer.

With Android logical queues, `DM_NVN_NQ_LAYOUT=1` experiments with skipping repeated vertex attribute and stream writes during the normal queue copy. It enables span copying. Within one handle the submitter compares each layout record with the previous write of the same kind, including the range and payload. Compact commands, special records, native packet hints and queue cuts clear the comparison history. Mode `1` pauses after 64 consecutive misses and resumes 256 pieces later with an empty history. Mode `2` keeps checking every layout. It can catch long runs of repeats after a section of frequently changing state. No layout data survives submission. This experiment is off by default.

Use `DM_NVN_NQ_STATS=1` to see omitted writes, bytes and pause counts every 300 frames. Compare against `DM_NVN_NQ_SPAN=1` with the same prefetch distance. Measure changing layouts as well as repeated layouts. The counters describe host queue traffic and do not measure GPU time.

To measure command queue prefetch, launch the same warmed host with `--env DM_NVN_NQ_PREFETCH=0` (default) and `--env DM_NVN_NQ_PREFETCH=16` in both orders. The setting counts upcoming control entries and is capped at 64. The queue hints up to four cache lines per piece, stops at the last entry or a link, and starts again when the main walker follows the link. A single record with an implicit length gets only a header hint. No command data is retained.

Keep `--env DM_NVN_NQ_SPAN=1 --env DM_NVN_NQ_REUSE=0 --env DM_NVN_NQ_STATS=1` fixed for this comparison. Compare the `queue copy frame` lines for equivalent 300-job windows and check the byte counts. This timer includes setup, copying and object snapshots for jobs of at least 128 KiB. Measure displayed FPS separately and compare frame and GPU percentiles at matching clocks. The timings overlap.

To test scratch buffer reuse, compare fresh processes with `--env DM_VK_SCRATCH_SPARE_MB=0` (default) and `--env DM_VK_SCRATCH_SPARE_MB=96`. Hold the ring policy, driver, cache and camera inputs constant. Each completed submission slot retains its first block and can lend extra blocks to other slots. The shared pool holds up to 32 idle blocks and at most the requested MiB, capped at 256 MiB. The limit covers spare capacity only. The pool retains unused buffers until reuse or process exit. A request must match the block size exactly. `DM_VK_SCRATCH_KEEP=1` keeps all blocks in the original slot.

With `--env DM_VK_PROF_SLOW=1`, the `slow replay scratch window 2400` line covers presents 2400 through 2699, including fast submissions. It appears when the next window begins. Allocated and reused MiB measure block capacity each time it enters a slot. One buffer may count multiple times. Allocation timing includes creation, binding and mapping. It can overlap texture upload time. Compare the frame median, 95th percentile and maximum separately. For individual slow submissions, the phases line separates setup, command execution and time outside both. The waits line estimates remaining time after subtracting measured work and correcting for texture lookups nested in draw descriptor updates.

To profile descriptor work in gameplay, add `--env DM_VK_SET_PROFILE=1 --env DM_VK_SET_PROFILE_START=2650`. This example arms the profiler at present 2650 and records the next 64 complete frames (2651–2714). Pick a start based on the scene's timing log. The profiler prints the costliest stage and shader pairs and disables itself. Remove both overrides for timing comparisons.

For GPU time add `--env DM_VK_PASS_TIMES=2`. Each 600-present window lists the most expensive dispatches by compute shader and render passes by dimensions, formats, attachment flags and final fragment shader. A render pass can use many shaders. Treat its final shader as a clue and check for failed queries or ungrouped time.

With `DM_VK_PASS_TIMES` enabled, the GPU pass gaps line measures the positive time from one timed interval's end to the next one's start within a submission. It separates pairs in one command buffer, pairs that cross command buffers at a normal boundary, and pairs crossing into a split pass. The reported times are totals per frame. Gaps can include copies, barriers, and other unmeasured commands. Overlaps count as zero time, and invalid intervals break the chain.

`--env DM_VK_PASS_BUDGET=3` tests both changes to the existing pass split schedule. Mode 1 counts work already recorded in the command buffer toward the first split, up to half the configured draw threshold. Mode 2 doubles the threshold after two splits of a continuous pass. Zero keeps the original schedule. The existing draw, depth, pacing and command buffer limits still apply. Compare the same warmed scene and build with the same `DM_VK_PASS_SPLIT` and `DM_VK_CB_DRAWS` values. Keep timing instrumentation identical within each pair and repeat without pass timestamps before adopting a change.

To inspect one render target add, for example, `--env DM_VK_TS_GROUP=1152x648:122:37:8:2550`. Use the dimensions and first two color formats from the pass log, followed by the draw interval and starting present. This captures one present with up to 4096 timestamps. For passes with at least 100 draws each group lists its first vertex and fragment shader keys. `same` means both keys held throughout the group. `mixed` means at least one changed. The GPU interval includes other work such as fixed-function processing. Remove diagnostic settings before measuring performance.

For the Arch SSH bridge over Tailscale, set both `ODIN_HOST` to the Odin’s Tailscale address and `NX2A_DEVICE` to the same address with `:5555` appended. The bridge uses `ODIN_HOST` for the connection. Check `~/bin/odin-bench --game oot status` before running.

## Depth-writing geometry draws

Enable `DM_VK_PASS_SPLIT_GS_DEPTH=1` to double the split threshold for geometry shader draws that test and write an attached depth buffer. Both pass splitting and depth splits must already be enabled. The renderer checks the depth state on every draw. All other split checks still apply. The default is off. A larger slice can save pass restarts or delay submission to the GPU. Compare the same warmed view with the option off and on and check both frame time and GPU time.

## Recorder completion updates

* `--env DM_VK_DQ_RETIRE=1` lets the recorder report completion once per group of up to 32 draw-related commands. It always reports the last completed record before sleeping and handles submissions and ring wraps individually. This option is off by default. Compare matched intervals with two-stage replay enabled. Check CPU time on both threads, drain waits and display pacing.

## Non-Negotiable Benchmarking Rules

1. **Never touch daily-driver caches directly.** Always use `devtools/bench_profile.py` (which atomically `mv`s `vk_pipeline_cache.bin`, `vk_gpl_warm.done`, `vk_gpl_warm.at`, `vk_compute_fill.done`, and `env.txt` into `.bench_daily_stash/` and restores them unconditionally in a `finally:` block).
2. **Never commit bench-only flags to `android.tsv`.** Flags like `DM_VK_PREWARM=0`, `DM_VK_NOPREWARM=1`, `DM_VK_GPL_WARM=0`, `DM_VK_COMPUTE_FILL=0`, and `DM_VK_FAST_DRAW=2` are strictly temporary test-profile overrides.
3. **Always compare at the same GPU clock and cool SoC temperature.** Lock or verify `gpuclk` (`--gpu-freq 900` or `1100`) and wait for SoC cooldown (`--cool-to 55`, reading `gpuss-*`/`cpu-*` zones only so charger PMIC temps don't stall cooldown) between runs — warm LPDDR5X/chassis states (>55 C start or >28 C battery) can add +0.5 ms of fake GPU regression even with `gpuclk` locked.
4. **Always warm before measuring.** When testing a new Turnip binary or new `IR3_X_*` / `TU_*` codegen flag, run a `--warm-s` pass first so pipeline compilation does not pollute steady-state `replay`, `recorder`, or `GPU` timings.
5. **Always visually inspect screenshots.** Pull `--screenshot` and inspect it before claiming a win. Zero visual cuts, zero lighting/foliage regressions, and zero memo/fast-draw differences (`0 differences`).
6. **Keep `adb shell` calls short.** Sleep on the host between short `adb shell` commands; long silent `adb shell` sessions drop over wireless ADB/Termux SSH.
7. **Bundle Turnip promotions.** Only update the daily-driver Turnip driver (triggering a full `v2` re-warm) when a bundled release delivers a clear, verified win across target games.

### Checking repeat graphics compilation stalls

Each benchmark tag keeps its own recorded pipeline list (`vk_pipelines.bin`) and its `.making`, `.skip` and `.suspect` markers alongside the Vulkan cache. The renderer can rewrite these files even with background prewarming disabled. A fresh tag starts without daily records. Use a single directory name as the tag. The production roster and markers are restored together with the daily cache.

For a repeat-miss test, use two separate fresh tags and a warm pass long enough to reach the target pipeline and allow a delayed save. Match clocks, scene and timing. Check the warm log for the specific slow shader pair, then confirm that a populated cache loaded on the second launch. Compare both the replay build messages and the maximum frame time across the same gameplay interval. A median alone can hide one long stall. A benchmark with pipeline prewarming disabled does not measure the frequency of these stalls under daily settings.

### Replaying recorded pipelines

Use `--prewarm-recorded` on a populated tag to let the renderer build recorded graphics pipelines at startup and enable its compute history path. The renderer still applies its compute limits and filters. Full graphics library and compute fills remain off. The default benchmark disables both workers for controlled timing. The separate `--warm-s` option plays the starting scene before measurement.

The graphics history belongs to the tag. The compute history comes from the device's game directory. Check the log for `prewarm:` and `compute pipelines made ahead:` before interpreting a run. A daily environment containing `DM_VK_NOPREWARM` will still suppress both, even with a value of zero. Compare identical routes and avoid treating unseen scenery as a cache regression.

## Streaming command lists

On Android, `DM_NVN_NQ_STREAM=1` allows logical queue replay to start on a complete piece of a large recording while the submitting thread copies the rest. This requires `DM_NVN_ENQ_FAST=2`, one handle, an empty queue and a contiguous command block of at least 256 KiB, optionally following waits. Capture disables it. The default is off.

With the same prerequisites, `DM_NVN_NQ_STREAM=2` starts after 128 KiB and allows a second handoff after another 256 KiB. Both points fall between complete control entries. A wait or fence ends eligibility for the second handoff. The producer can finish the remaining commands while the worker processes the middle section.

The replay worker keeps the same submission open until the producer finishes. Event signals and fences still cover their original commands. Compare displayed intervals, CPU time, GPU time and screenshots with the same warmed cache. Shorter elapsed time can come from overlap even when CPU usage increases.

## Reusing consecutive image slots

On Android, `DM_VK_IMG_RUNS=1` lets a foreground image borrow adjacent free slots when no suitable standalone spare is available. This experiment is off by default. It keeps a reserve for small images and returns the full range at the existing GPU retirement point. It never waits for the allocation helper. Requests that do not fit use the usual allocation path.

Compare from launch with the same camera route and prewarmed pipelines. Check allocation time on the recording thread, live image memory, display intervals and slow game frames. Borrowing slots may make another class block necessary later.
