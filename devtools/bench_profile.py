#!/usr/bin/env python3
"""Isolated A/B benchmark runner for Android ports.

Protects the device daily-driver state (full pre-warmed vk_pipeline_cache.bin,
the recorded graphics pipeline list and markers, vk_gpl_warm.done, env.txt, libdmhost.so, libvulkan_freedreno.so) by atomically
moving files into a stash directory on the device before each test and
unconditionally restoring them on exit (including Ctrl-C / errors).

Device and package are resolved via devtools/device.py (devtools/device.json,
NX2A_DEVICE, NX2A_PACKAGE, or NX2A_GAME) -- never hard-coded.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import device  # noqa: E402

STASH_REL = ".bench_daily_stash"
CACHE_REL = ".bench_caches"
TMP_DIR = "/data/local/tmp/nx2a_bench"
# The renderer rewrites the pipeline roster and reads its crash markers even
# when background compilation is disabled. Keep those files per tag too.
ROSTER = "vk_pipelines.bin vk_pipelines.making vk_pipelines.skip vk_pipelines.suspect"
BENCH_FILES = f"vk_pipeline_cache.bin {ROSTER}"
DAILY_FILES = "vk_pipeline_cache.bin vk_gpl_warm.done vk_gpl_warm.at vk_compute_fill.done env.txt"


def _adb_cmd():
    env_adb = os.environ.get("NX2A_ADB") or os.environ.get("ADB")
    if env_adb:
        base = [env_adb]
        if device.SERIAL:
            base += ["-s", device.SERIAL]
        return base
    return list(device.ADB)


def adb(args, check=True, capture=True, retries=4):
    cmd = _adb_cmd() + list(args)
    r = None
    for attempt in range(retries):
        r = subprocess.run(cmd, text=True, capture_output=capture)
        if r.returncode == 0:
            return r
        if (r.returncode == 255 or any(k in (r.stderr or "") for k in ("Connection reset", "lost connection", "timed out", "Broken pipe"))) and attempt + 1 < retries:
            time.sleep(2)
            continue
        break
    if check and r.returncode != 0:
        sys.stderr.write(f"[bench] adb failed ({r.returncode}): {cmd}\n{r.stderr}\n")
        sys.exit(r.returncode)
    return r


def sh(script, check=True):
    return adb(["shell", script], check=check).stdout


def app_lib_dir():
    out = sh(f"pm path {shlex.quote(device.PKG)}").strip()
    m = re.search(r"package:(.+)", out)
    if not m:
        sys.exit(f"[bench] package not installed: {device.PKG}")
    apk = m.group(1).strip()
    return f"{os.path.dirname(apk)}/lib/arm64"


def device_temp_c():
    out = sh(
        "for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null); case \"$t\" in gpuss*|cpu-*) cat $z/temp 2>/dev/null;; esac; done | sort -nr | head -n 1"
    ).strip()
    try:
        v = int(out)
        return v / 1000.0 if v > 1000 else float(v)
    except ValueError:
        return -1.0


def wait_cool(target_c, max_wait_s=90):
    if target_c <= 0:
        return
    t0 = time.monotonic()
    while True:
        cur = device_temp_c()
        if cur < 0 or cur <= target_c:
            print(f"[bench] SoC temp ready: {cur:.1f} C (target <= {target_c:.1f} C)")
            return
        if time.monotonic() - t0 >= max_wait_s:
            print(f"[bench] cooldown timeout ({max_wait_s}s); continuing at {cur:.1f} C")
            return
        print(f"[bench] cooling: {cur:.1f} C -> target <= {target_c:.1f} C ...")
        time.sleep(8)


def stash_exists():
    return (
        sh(f"[ -d {shlex.quote(device.FILES + '/' + STASH_REL)} ] && echo YES || echo NO").strip()
        == "YES"
    )


def restore_daily():
    fdir = shlex.quote(device.FILES)
    stash = shlex.quote(f"{device.FILES}/{STASH_REL}")
    libdir = shlex.quote(app_lib_dir())
    pkg = shlex.quote(device.PKG)
    script = f"""
set -e
am force-stop {pkg} >/dev/null 2>&1 || true
if [ -d {stash} ]; then
  for name in {DAILY_FILES} {ROSTER}; do
    # An interrupted stash can leave some files untouched. An explicit
    # absence marker also makes restore idempotent after a partial restore.
    if [ -e {stash}/"$name" ]; then
      mv -f {stash}/"$name" {fdir}/"$name" || exit 1
    elif [ -e {stash}/"$name.absent" ]; then
      rm -f {fdir}/"$name" {stash}/"$name.absent" || exit 1
    elif [ ! -e {TMP_DIR}/tracked ]; then
      # Compatibility with stashes created before roster isolation.
      case "$name" in vk_pipelines.*) ;; *) rm -f {fdir}/"$name" || exit 1 ;; esac
    fi
  done
  if [ -f {TMP_DIR}/daily_libdmhost.so ]; then
    cp {TMP_DIR}/daily_libdmhost.so {libdir}/libdmhost.so
    chmod 755 {libdir}/libdmhost.so
  fi
  if [ -f {TMP_DIR}/daily_libvulkan_freedreno.so ]; then
    cp {TMP_DIR}/daily_libvulkan_freedreno.so {libdir}/libvulkan_freedreno.so
    chmod 755 {libdir}/libvulkan_freedreno.so
  fi
  rmdir {stash} || exit 1
  echo RESTORED_DAILY
else
  echo NO_STASH
fi
rm -rf {TMP_DIR}
svc power stayon false >/dev/null 2>&1 || true
if [ -e /sys/class/kgsl/kgsl-3d0/devfreq/min_freq ]; then echo 160000000 > /sys/class/kgsl/kgsl-3d0/devfreq/min_freq 2>/dev/null || su -c "echo 160000000 > /sys/class/kgsl/kgsl-3d0/devfreq/min_freq" </dev/null >/dev/null 2>&1 || true; fi
"""
    out = sh(script).strip()
    print(f"[bench] restore: {out}")


def stash_daily(bench_tag, host_so, driver_so, extra_envs, gpu_freq_mhz, *, prewarm_recorded=False):
    fdir = shlex.quote(device.FILES)
    stash = shlex.quote(f"{device.FILES}/{STASH_REL}")
    cdir = shlex.quote(f"{device.FILES}/{CACHE_REL}/{bench_tag}")
    libdir = shlex.quote(app_lib_dir())
    pkg = shlex.quote(device.PKG)

    if host_so:
        adb(["push", host_so, f"{TMP_DIR}/test_libdmhost.so"])
    if driver_so:
        adb(["push", driver_so, f"{TMP_DIR}/test_libvulkan_freedreno.so"])

    # NOPREWARM is a presence check. Assigning it "0" still disables both
    # workers. Leave it out when replaying a tag's recorded pipelines.
    env_lines = [
        "DM_VK_GPL_WARM=0",
        "DM_VK_COMPUTE_FILL=0",
        # The host normally defers saves for 90 s. Short isolated passes are
        # force-stopped, so waiting that long can discard the entire warm-up.
        # An explicit --env later in the file still wins.
        "DM_VK_PCACHE_SAVE_DELAY_S=5",
    ]
    if prewarm_recorded:
        env_lines.append("DM_VK_COMPUTE_MET_AHEAD=1")
    else:
        env_lines.extend(["DM_VK_PREWARM=0", "DM_VK_NOPREWARM=1"])
    if gpu_freq_mhz:
        env_lines.extend([
            "DM_GPU_FLOOR_AUTO=0",
            "DM_GPU_FLOOR_HOLD=0",
            f"DM_GPU_MIN_FREQ={int(gpu_freq_mhz) * 1000000}",
        ])
    env_lines.extend(extra_envs)
    env_append = "\n".join(env_lines)

    script = f"""
set -e
am force-stop {pkg} >/dev/null 2>&1 || true
mkdir -p {cdir}
touch {TMP_DIR}/tracked
mkdir {stash}
for name in {DAILY_FILES} {ROSTER}; do
  if [ -e {fdir}/"$name" ]; then
    mv {fdir}/"$name" {stash}/"$name"
  else
    touch {stash}/"$name.absent"
  fi
done
# Keep the last successful run intact if the app exits or the link drops.
for name in {BENCH_FILES}; do
  if [ -f {cdir}/"$name" ]; then cp -p {cdir}/"$name" {fdir}/"$name"; fi
done
[ -f {stash}/env.txt ] && cp {stash}/env.txt {fdir}/env.txt || touch {fdir}/env.txt
cat >> {fdir}/env.txt << 'EOF_BENCH_ENV'

# --- isolated bench_profile overrides (auto-removed on restore) ---
{env_append}
EOF_BENCH_ENV
if [ -f {TMP_DIR}/test_libdmhost.so ]; then
  cp {libdir}/libdmhost.so {TMP_DIR}/daily_libdmhost.so
  cp {TMP_DIR}/test_libdmhost.so {libdir}/libdmhost.so
  chmod 755 {libdir}/libdmhost.so
fi
if [ -f {TMP_DIR}/test_libvulkan_freedreno.so ]; then
  cp {libdir}/libvulkan_freedreno.so {TMP_DIR}/daily_libvulkan_freedreno.so
  cp {TMP_DIR}/test_libvulkan_freedreno.so {libdir}/libvulkan_freedreno.so
  chmod 755 {libdir}/libvulkan_freedreno.so
fi
"""
    sh(script)
    print(f"[bench] daily-driver stashed safely; active bench tag = {bench_tag}")


def save_bench_cache(bench_tag):
    fdir = shlex.quote(device.FILES)
    cdir = shlex.quote(f"{device.FILES}/{CACHE_REL}/{bench_tag}")
    sh(
        f'for name in {BENCH_FILES}; do if [ -f {fdir}/"$name" ]; then '
        f'mv -f {fdir}/"$name" {cdir}/"$name" || exit 1; else rm -f {cdir}/"$name" || exit 1; fi; done',
    )


def run_pass(label, boot_s, presses, press_interval_s, measure_s, screenshot_out=None):
    pkg = shlex.quote(device.PKG)
    fdir = shlex.quote(device.FILES)
    print(f"[bench] === {label} (start temp {device_temp_c():.1f} C) ===")
    sh(
        f"am force-stop {pkg}; svc power stayon true; input keyevent 224; wm dismiss-keyguard; "
        f"monkey -p {pkg} -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1"
    )
    time.sleep(boot_s)
    if presses > 0:
        # A failed launch can leave the previous app focused. Never send
        # controller input to it, including when focus changes between presses.
        sh(f"""
pkg={pkg}
i=0
while [ "$i" -lt {presses} ]; do
  focus=$(dumpsys window | sed -n '/mCurrentFocus=/p' | head -1)
  case "$focus" in
    *" $pkg/"*) ;;
    *) echo "[bench] target window is not focused; stopping before button input" >&2; exit 1 ;;
  esac
  input keyevent 96 || exit 1
  i=$((i+1))
  if [ "$i" -lt {presses} ]; then sleep {press_interval_s}; fi
done
""")
        time.sleep(press_interval_s)
    time.sleep(measure_s)
    # Sample before screencap or a slow wireless transfer can affect timings.
    end_temp = device_temp_c()
    gpu_clk = sh("cat /sys/class/kgsl/kgsl-3d0/gpuclk 2>/dev/null || echo 0").strip()
    summary = sh(
        f"grep -E 'CRASH|timing up to frame|replay per frame|two-stage replay per frame' {fdir}/log.txt 2>/dev/null | tail -n 16",
        check=False,
    )
    if screenshot_out:
        sh(f"screencap -p {TMP_DIR}/shot.png")
    sh(f"am force-stop {pkg}", check=False)
    if screenshot_out:
        adb(["pull", f"{TMP_DIR}/shot.png", screenshot_out])
    print(f"[bench] {label} END: temp={end_temp:.1f} C, gpuclk={gpu_clk}")
    print(summary.strip())
    return summary


def cmd_status(_args):
    mode = "BENCH (stash present!)" if stash_exists() else "DAILY-DRIVER (clean)"
    fdir = shlex.quote(device.FILES)
    info = sh(
        f"ls -lh {fdir}/vk_pipeline_cache.bin {fdir}/vk_gpl_warm.done 2>/dev/null || true; "
        f"echo BENCH_CACHES:; ls -lh {fdir}/{CACHE_REL}/*/*.bin 2>/dev/null || echo '(none)'",
        check=False,
    ).strip()
    print(f"package: {device.PKG}")
    print(f"serial:  {device.SERIAL or '(default)'}")
    print(f"mode:    {mode}")
    print(f"temp:    {device_temp_c():.1f} C")
    print(info)


def cmd_restore(_args):
    restore_daily()


def cmd_run(args):
    # A refused run must never enter the restore handler. The binary backups
    # are shared across packages, so reserve their directory before uploading.
    if stash_exists():
        sys.exit("[bench] Existing daily stash. Check for an active benchmark before using restore.")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.tag) or args.tag in (".", ".."):
        sys.exit("[bench] Use a single cache directory name for --tag.")
    prewarm_recorded = getattr(args, "prewarm_recorded", False)
    if prewarm_recorded and any(e.partition("=")[0] == "DM_VK_NOPREWARM" for e in args.env or []):
        sys.exit("[bench] Remove DM_VK_NOPREWARM when using --prewarm-recorded. Even 0 disables it.")
    if sh(f"mkdir {TMP_DIR} 2>/dev/null && echo OK || echo BUSY").strip() != "OK":
        sys.exit("[bench] Cannot reserve the device benchmark directory. Check for an active run or interrupted restore.")
    try:
        stash_daily(args.tag, args.host, args.driver, args.env or [], args.gpu_freq,
                    prewarm_recorded=prewarm_recorded)
        if args.warm_s > 0:
            wait_cool(args.cool_to)
            run_pass("WARM PASS", args.boot_s, args.presses, args.press_interval, args.warm_s, None)
        wait_cool(args.cool_to)
        run_pass(
            "MEASURED PASS",
            args.boot_s,
            args.presses,
            args.press_interval,
            args.measure_s,
            args.screenshot,
        )
        save_bench_cache(args.tag)
    finally:
        restore_daily()


def main():
    ap = argparse.ArgumentParser(description="Isolated A/B benchmark runner (preserves daily-driver cache & env)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show whether device is in daily-driver or bench mode")
    sub.add_parser("restore", help="Restore daily-driver cache, env, and binaries from stash")

    rp = sub.add_parser("run", help="Run an isolated A/B benchmark and auto-restore daily-driver state")
    rp.add_argument("--tag", required=True, help="Bench cache tag (e.g. fix19-base, fix20-exp1)")
    rp.add_argument("--host", help="Path to candidate libdmhost.so")
    rp.add_argument("--driver", help="Path to candidate libvulkan_freedreno.so")
    rp.add_argument("--env", action="append", help="Extra KEY=VALUE env override (repeatable)")
    rp.add_argument("--gpu-freq", type=int, default=0, help="Lock minimum GPU clock in MHz (e.g. 900 or 1100)")
    rp.add_argument("--boot-s", type=int, default=16, help="Seconds to wait after launch before pressing A")
    rp.add_argument("--presses", type=int, default=5, help="Number of A presses (keyevent 96) to enter save")
    rp.add_argument("--press-interval", type=int, default=3, help="Seconds between A presses")
    rp.add_argument("--prewarm-recorded", action="store_true",
                    help="Allow recorded graphics and compute pipelines to build at startup. Leave full cache fills off.")
    rp.add_argument("--warm-s", type=int, default=0, help="Optional cold-cache warm pass seconds before measured pass")
    rp.add_argument("--measure-s", type=int, default=45, help="Steady-state measurement seconds")
    rp.add_argument("--cool-to", type=float, default=55.0, help="Wait for SoC temp <= C before each pass (0 disables)")
    rp.add_argument("--screenshot", help="Local path to save end-of-run PNG screenshot for visual verification")

    args = ap.parse_args()
    {"status": cmd_status, "restore": cmd_restore, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
