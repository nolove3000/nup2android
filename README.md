<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img alt="nup2android" src="docs/images/logo.svg" height="140">
  </picture>
</h1>

Port your own Nintendo Switch games to Android, natively: the game's own arm64 code runs on the device, with the Switch's system services stood in for by a host and NVN graphics replayed on Vulkan. Pick the game's folder, click **Port**, and get an APK plus the game's data, installed on your device if you like. Bring your own game as a NUP container (game files that are already plain); the tool **holds no keys and decrypts nothing**, and nothing from any game is in this repository.

> **No decryption and no de-obfuscation happen anywhere in this codebase.** nup2android has no key handling, no key search, no AES or other cipher run over game content, and no code that unscrambles or unmasks a game's files. It reads one input, a NUP container whose files are already plain, and it cannot open NSP, XCI, NSZ or XCZ packages. Where a game's own archives are encrypted or scrambled (some Unreal paks and IoStore containers, RAGE RPF6 archives, masked CRI CPK tables, and the like), the tool reports them and leaves them closed, and that game is simply not supported. No keys, no game files and nothing taken from a game are in this repository or its releases.
>
> **nup2android is an independent hard fork.** It started from [nx2android](https://github.com/shirai91/nx2android) and [nxnative](https://github.com/seedds/nxnative) (MIT, with thanks to their authors), and is now its own project in its own repository with its own history: it is not part of their fork network on GitHub and does not depend on those repositories existing. What other projects ship or do is not a statement about this one.

This is the Android port of [nxnative](https://github.com/seedds/nxnative), which does the same on iPhone and iPad. Supported games: [Games](#games).

## This fork: Nintendo Switch 2 games

nup2android is a hard fork of [nx2android](https://github.com/shirai91/nx2android) that reads games only as NUP containers ([Game files](#game-files)) and has had every decryption and de-obfuscation path removed. It adds Nintendo Switch 2 games to the porter, tuned on an AYN Odin 3 (Snapdragon 8 Elite, Adreno 830, with a bundled custom [Mesa Turnip A830](https://github.com/DeathKhan/mesa-turnip-a830) driver for supported Adreno 830 profiles). It also keeps the vendored nxnative trued up with upstream: nx2android's and nxnative's commits are taken one by one onto the fork's own work, with nxnative's Metal fixes ported to the Vulkan backend where they apply.

**Download:** builds of the porter for Windows, macOS and Linux are published on this repository's [Releases](https://github.com/DeathKhan/nup2android/releases) page.

Screenshots from the Odin 3 (the game's own picture, overlay off); frame rates as measured there.

| | |
|:---:|:---:|
| ![Donkey Kong Bananza](docs/images/donkey-kong-bananza.jpg)<br>Donkey Kong Bananza<br><sub>this fork · update v458752 with DLC · 60 fps (its movies at 30)</sub> | ![Nintendo Switch 2 Welcome Tour](docs/images/nintendo-switch-2-welcome-tour.jpg)<br>Nintendo Switch 2 Welcome Tour<br><sub>this fork · update 1.0.4 · 60 fps in the intro and expo hall (with the app's frame cap at 30 here: GPU 4-22 ms a frame)</sub> |
| ![The Legend of Zelda: Ocarina of Time](docs/images/the-legend-of-zelda-ocarina-of-time.jpg)<br>The Legend of Zelda: Ocarina of Time<br><sub>this fork · update v131072 · locked 60 fps in Kokiri Village, Open Hyrule Field & interiors on AYN Odin 3 with bundled Turnip A830 driver (`OOT-fix24`), zero visual cuts, and live pause-menu resolution/upscaler/40 fps controls · **work in progress**: title movie enhancement network is skipped</sub> | |

| Game | State on the Odin 3 (bundled [Turnip A830 `OOT-fix24`](https://github.com/DeathKhan/mesa-turnip-a830)) |
|---|---|
| The Legend of Zelda: Ocarina of Time (Switch 2) | **Locked 60.0 fps** in heavy Kokiri Village (`16.56–16.60 ms` frame time p50, `15.60–15.74 ms` GPU p50, `5.33 ms` replay CPU with `DM_VK_EVENT_GATE=1` + `DM_VK_IDLE_FEED=4` + `NSLOT=16` + `DM_VK_COMP_CTL=1` + `DM_VK_BAR_OPT=3` + `OOT-fix24` UBWC swapchain), **59–60 fps** in Open Hyrule Field (`16.86 ms` frame p50, `15.65 ms` GPU busy), **locked 60 fps** in interiors, zero visual cuts, mailbox presentation, low-latency stick input, and live pause-menu resolution/SGSR/40 fps cap controls |
| Donkey Kong Bananza (Switch 2, with DLC) | **40–60 fps** (60 fps in most play, movies at 30; heavy Peel Peak 15.8k–16.8k-draw scene GPU cut **18.58 → 14.50 ms (-22.0%)** with SYSMEM + `OOT-fix24` + `DM_VK_BAR_OPT=3`, CPU replay **15.53 → 8.70 ms (-44.0%)** and recorder **12.43 → 9.43 ms (-24.1%)** with `DM_PIN_REPLAY=prime_split` + `DM_VK_FAST_STORAGE=1` + `DM_VK_POOL_SVM=1` + `DM_NVN_ENQ_FAST=2`, NVN submit+present cut to **7.65 ms**; `OOT-fix24` no-WFI in-pass occlusion queries cut GPU p95 by a further **-0.4 ms** and submit+present p95 **-0.7 ms** with real visibility queries intact); handheld mode by default |
| Nintendo Switch 2 Welcome Tour (Switch 2) | **Locked 60 fps** (intro video, expo hall, and mouse exhibits; steady-state GPU cut **3.16 → 2.57 ms (-18.7%)**, CPU replay **-29%**) |
| Pokémon Legends: Arceus (Switch) | **Locked 60 fps** at real-time speed (Obsidian Fieldlands GPU cut **6.67 → 6.01 ms (-9.9%)**); pause menu picks 60 or 30 |
| The Legend of Zelda: Breath of the Wild (Switch) | **Locked 60 fps** outdoors in Hyrule Field (`9.7–10.6 ms` GPU p50 at `607 MHz` / `51 °C`, `7.2 ms` at `832 MHz`, `4.1 ms` Turnip recorder, zero visual cuts) |
| The Legend of Zelda: Tears of the Kingdom (Switch) | **Locked 60 fps** in caves/interiors (`10.4 ms` GPU p50 at `607 MHz` / `54 °C`, `3.5 ms` Turnip recorder, two-stage replay `DM_VK_MT_REPLAY=2`, alias-region exhaustion fixed) |
| Super Mario Odyssey (Switch) | **Locked 60 fps** in Cascade Kingdom (`6.88–7.80 ms` GPU p50 / `8.08 ms` replay CPU at `443 MHz` / `47 °C`; SYSMEM + `OOT-fix24` + `DM_VK_BAR_OPT=3` + `DM_NVN_ENQ_FAST=2` eliminates Cascade Kingdom entry drop `24.63 → 16.46 ms`; let first-launch shader prewarm finish after driver updates); shake to throw Cappy |
| Kirby and the Forgotten Land (Switch) | **Locked 60 fps** in Waddle Dee Town (GPU cut **7.89 → 7.51 ms (-4.8%)**) |
| Animal Crossing: New Horizons (Switch) | **Locked 60 / 30 fps** (Isabelle broadcast GPU cut **4.13 → 2.75 ms (-33.4%)**) |
| Tomodachi Life: Living the Dream (Switch) | **Locked 30 fps** (native cap; GPU cut **5.37 → 5.24 ms (-2.4%)**) |

What the Switch 2 support adds, in short:

- **Porter:** reads a game as a NUP container in place (base game, update and DLC, no keys needed), packs DLC as images, and takes an icon from an `icons` folder (`porter config icons <dir>`).
- **Shaders:** NVN2 control sections, Ampere (sm86) jobs, push constants in bank 24, raw global memory through a pool table and buffer device addresses, per-vertex fragment inputs through a generated geometry shader on drivers without fragment-shader barycentrics, and task / mesh shaders run as compute plus an indirect draw on drivers without mesh shaders.
- **Host:** the Switch 2 additions to vi, hid, oe and time; 614.4 MHz NVN timestamps; acceleration-structure size queries; zero-copy H.264 video (MediaCodec into Vulkan); memory pools backed on first GPU use and an image budget, so games with large pools fit in 16 GB; texture handle tables in one shared descriptor set.
- **Bananza fixes:** the NDSR neural upscaler replaced by live-switchable Bilinear / Cubic / Snapdragon GSR 1 (linear HDR) scaling, live in-game 10-preset render resolution selector, lazy terrain unit-heap patching (`unit_heap_lazy`, saving ~240–400 MiB RAM), dynamic submission slots with idle pool retirement, real occlusion queries (the pink skin), geometry-shader side effects run once per primitive on Adreno (terrain gaps), and the game's present-interval controller kept on its own pacing.

- **Ocarina of Time fixes & Turnip A830 optimizations:** texture handles read from material tables bound as texture and sampler pools in the shared descriptor set, wave-parallel mesh batching + dirty-domain barriers, reciprocal zero-divisor guard (eliminating fog/light blowout), late-pool dirty-state preservation (fixing Deku Tree boss floor & foliage), unbuffered touch/gamepad input + mailbox presentation, live in-game pause menu (internal resolution levels, Bilinear / SGSR 1 upscaler toggle, 60/40/30 fps cap, GPU clock floor/ceiling, visuals sliders), and a bundled custom [Mesa Turnip A830](https://github.com/DeathKhan/mesa-turnip-a830) driver (`OOT-fix24`: zero-cut early-preamble FS, zero-spill wave occupancy optimization, thread-private LDS promotion, `rsq+sqrt` SFU elimination, native FTZ elision, byte-repack collapse, `tu_cs_reset` command-stream BO retention, ARMv8.6-A Full-LTO build, and non-root `KGSL_PROP_PWR_CONSTRAINT` GPU turbo fallback for Android 14–16 Snapdragon devices).

Only your own dumps can be ported: this repository holds no game files, keys or built apps.

## Games

These games play on Android. Tested on a Lenovo Legion Y700 (Snapdragon 8 Elite, Adreno 830), unless a game names another device. Adreno and Xclipse are the established targets. See [experimental XRING O3 support](packaging/INSTALL.md#experimental-xring-o3-support) for the stock Mali driver.

| | |
|:---:|:---:|
| ![13 Sentinels: Aegis Rim](docs/images/13-sentinels.jpg)<br>13 Sentinels: Aegis Rim<br><sub>`v0.1.3` · update 1.10 · 60 fps</sub> | ![Advance Wars 1+2: Re-Boot Camp](docs/images/advance-wars-1-2-re-boot-camp.jpg)<br>Advance Wars 1+2: Re-Boot Camp<br><sub>`v0.1.3` · base game 1.0.0 · 60 fps (30 in battle on Switch)</sub> |
| ![Animal Crossing: New Horizons](docs/images/animal-crossing-new-horizons.jpg)<br>Animal Crossing: New Horizons<br><sub>`v0.4.0` · update 3.0.3 · 30 fps (as on Switch) · local play over Wi-Fi with Switches that run ldn_mitm (Atmosphère 1.11.2 needs ldn_mitm 1.21.2)</sub> | ![Blasphemous 2](docs/images/blasphemous-2.jpg)<br>Blasphemous 2<br><sub>`v0.1.3` · update 1.0.8 · 60 fps</sub> |
| ![Captain Toad: Treasure Tracker](docs/images/captain-toad-treasure-tracker.jpg)<br>Captain Toad: Treasure Tracker<br><sub>`v0.1.3` · update 1.4.2 · 60 fps</sub> | ![Castlevania: Belmont's Curse](docs/images/castlevania-belmonts-curse.jpg)<br>Castlevania: Belmont's Curse<br><sub>`v0.2.0` · update 1.1.0 · 60 fps</sub> |
| ![Celeste](docs/images/celeste.jpg)<br>Celeste<br><sub>`v0.1.3` · update 1.4.1.1 · 60 fps</sub> | ![Dark Souls: Remastered](docs/images/dark-souls-remastered.jpg)<br>Dark Souls: Remastered<br><sub>`v0.4.0` · update 1.0.3 · 30 fps</sub> |
| ![Disco Elysium - The Final Cut](docs/images/disco-elysium-the-final-cut.jpg)<br>Disco Elysium - The Final Cut<br><sub>`v0.4.0` · base game 1.0.7 · 30 fps (as on Switch) · tested on the Sony XQ-DQ72 and the OnePlus 15</sub> | ![Donkey Kong Country Returns HD](docs/images/donkey-kong-country-returns-hd.jpg)<br>Donkey Kong Country Returns HD<br><sub>`v0.1.3` · update 1.1.0 · 60 fps</sub> |
| ![Final Fantasy Resonance](docs/images/final-fantasy-resonance.jpg)<br>Final Fantasy Resonance<br><sub>`v0.4.0` · update 1.0.1 · 60 fps</sub> | ![Fire Emblem Engage](docs/images/fire-emblem-engage.jpg)<br>Fire Emblem Engage<br><sub>`v0.4.0` · update 2.0.0 · 60 fps (30 on Switch) · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver; Qualcomm's own driver mis-draws Engage Attacks (#122)</sub> |
| ![FM24 Touch](docs/images/fm24-touch.jpg)<br>FM24 Touch<br><sub>`v0.4.0` · update 1.0.1 · 60 fps · OpenGL ES · touch or controller</sub> | ![Football Manager 26 Touch](docs/images/football-manager-26-touch.jpg)<br>Football Manager 26 Touch<br><sub>`v0.4.0` · update 1.0.2 · 30 fps (as on Switch) · played by touch · port with a Turnip Vulkan driver (the crowd glitches on Qualcomm's driver)</sub> |
| ![Graveyard Keeper 2](docs/images/graveyard-keeper-2.jpg)<br>Graveyard Keeper 2<br><sub>`v0.1.2` · update 1.0.4 · 60 fps (30 on Switch)</sub> | ![Hades II](docs/images/hades-ii.jpg)<br>Hades II<br><sub>`v0.1.2` · update 1.0 · 60 fps</sub> |
| ![Hollow Knight: Silksong](docs/images/hollow-knight-silksong.jpg)<br>Hollow Knight: Silksong<br><sub>`v0.1.3` · update 1.0.30000 · 60 fps</sub> | ![Kirby and the Forgotten Land](docs/images/kirby-and-the-forgotten-land.jpg)<br>Kirby and the Forgotten Land<br><sub>`v0.4.0` · update 1.1.0 · 30 fps (as on Switch) · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver</sub> |
| ![Lonely Mountains: Downhill](docs/images/lonely-mountains-downhill.png)<br>Lonely Mountains: Downhill<br><sub>`v0.3.0` · base game 1.0.5 · 60 fps on Retroid Pocket 6 with PurpleVK · **work in progress**: brief transition glitch and occasional black/white flashes</sub> | ![Mario vs. Donkey Kong](docs/images/mario-vs-donkey-kong.jpg)<br>Mario vs. Donkey Kong<br><sub>`v0.1.3` · update 1.0.1 · 60 fps</sub> |
| ![Mega Man Battle Network Legacy Collection Vol. 1](docs/images/mega-man-battle-network-legacy-collection-vol-1.jpg)<br>Mega Man Battle Network Legacy Collection Vol. 1<br><sub>`v0.4.0` · update 1.0.2 · 60 fps · tested on the AYN Odin 2 (Adreno 740) with a Turnip Vulkan driver (Qualcomm's driver crashes or runs at 30) · **work in progress**: tested to Battle Network 1's opening; the launcher's menus draw fully from the second port after a first run (it builds some shaders at run time)</sub> | ![Mega Man Battle Network Legacy Collection Vol. 2](docs/images/mega-man-battle-network-legacy-collection-vol-2.jpg)<br>Mega Man Battle Network Legacy Collection Vol. 2<br><sub>`v0.4.0` · update 1.0.3 · 60 fps · tested on the AYN Odin 2 (Adreno 740) with a Turnip Vulkan driver · **work in progress**: tested to Battle Network 4's opening; the launcher's menus draw fully from the second port after a first run (it builds some shaders at run time)</sub> |
| ![Metroid Dread](docs/images/metroid-dread.jpg)<br>Metroid Dread<br><sub>`v0.3.0` · update 2.1.0 · 60 fps</sub> | ![NEO: The World Ends with You](docs/images/neo-the-world-ends-with-you.jpg)<br>NEO: The World Ends with You<br><sub>`v0.1.2` · update 1.03</sub> |
| ![OCTOPATH TRAVELER 0](docs/images/octopath-traveler-0.jpg)<br>OCTOPATH TRAVELER 0<br><sub>`v0.4.0` · update 1.0.5 · 60 fps · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver</sub> | ![Paper Mario: The Origami King](docs/images/paper-mario-the-origami-king.jpg)<br>Paper Mario: The Origami King<br><sub>`v0.2.0` · update 1.0.1 · 60 fps (30 on Switch)</sub> |
| ![Paper Mario: The Thousand-Year Door](docs/images/paper-mario-the-thousand-year-door.jpg)<br>Paper Mario: The Thousand-Year Door<br><sub>`v0.2.0` · update 1.0.1 · 60 fps (30 on Switch) · **work in progress**: playable, but lighting flickers (walls go black for single frames after a fall)</sub> | ![Picross S+](docs/images/picross-s-plus.png)<br>Picross S+<br><sub>`v0.3.0` · update 1.0.1 · Retroid Pocket 6 / PurpleVK · menu and puzzle verified; **Mali rendering issues**</sub> |
| ![Pokémon Brilliant Diamond](docs/images/pokemon-brilliant-diamond.jpg)<br>Pokémon Brilliant Diamond<br><sub>`v0.4.0` · update 1.3.0 · 60 fps (30 on Switch) · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver</sub> | ![Pokémon Legends: Arceus](docs/images/pokemon-legends-arceus.jpg)<br>Pokémon Legends: Arceus<br><sub>`v0.4.0` · update 1.1.1 · 30 fps (as on Switch) · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver</sub> |
| ![Pokémon Legends: Z-A](docs/images/pokemon-legends-z-a.jpg)<br>Pokémon Legends: Z-A<br><sub>`v0.3.0` · update 2.0.2 · 30 fps (as on Switch) · **tested to Lumiose station**: the city and battles not checked yet</sub> | ![Pokémon Mystery Dungeon Rescue Team DX](docs/images/pokemon-mystery-dungeon-rescue-team-dx.jpg)<br>Pokémon Mystery Dungeon Rescue Team DX<br><sub>`v0.4.0` · update 1.0.2 · 60 fps (30 on Switch) · tested on the AYN Odin 2 (Adreno 740) with a Turnip Vulkan driver</sub> |
| ![Pokémon Scarlet](docs/images/pokemon-scarlet.jpg)<br>Pokémon Scarlet<br><sub>`v0.4.0` · update 4.0.0 · 50–60 fps (30 on Switch) · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver · **work in progress**: tested in the opening and the South Province fields</sub> | ![Pokémon Shield](docs/images/pokemon-shield.jpg)<br>Pokémon Shield<br><sub>`v0.4.0` · update 1.3.2 · 30 fps (as on Switch; 60 runs the game twice as fast) · tested on the AYN Odin 2 (Adreno 740) with a Turnip Vulkan driver · **tested to Postwick**: battles not checked yet</sub> |
| ![Pokémon Sword](docs/images/pokemon-sword.jpg)<br>Pokémon Sword<br><sub>`v0.4.0` · update 1.3.2 · 30 fps (as on Switch; 60 runs the game twice as fast) · tested on the AYN Odin 2 (Adreno 740) with a Turnip Vulkan driver · **tested to Postwick**: battles not checked yet</sub> | ![South Park: The Stick of Truth](docs/images/south-park-the-stick-of-truth.jpg)<br>South Park: The Stick of Truth<br><sub>`v0.3.1` · base game 1.0.0 · 30 fps · a Vulkan 1.3 driver is needed (Turnip packed on the Adreno 640)</sub> |
| ![Super Mario 3D World + Bowser's Fury](docs/images/super-mario-3d-world-bowsers-fury.jpg)<br>Super Mario 3D World + Bowser's Fury<br><sub>`v0.4.0` · update 1.2.2 · 60 fps · tested on the AYN Thor (Adreno 740) with a Turnip Vulkan driver</sub> | ![Super Mario Bros. Wonder](docs/images/super-mario-bros-wonder.jpg)<br>Super Mario Bros. Wonder<br><sub>`v0.1.3` · update 1.2.1 · 60 fps, dips to 40</sub> |
| ![Super Mario Odyssey](docs/images/super-mario-odyssey.jpg)<br>Super Mario Odyssey<br><sub>`v0.2.0` · update 1.4.1 · 60 fps · shake the device to throw Cappy</sub> | ![Tales of Eternia Remastered](docs/images/tales-of-eternia-remastered.jpg)<br>Tales of Eternia Remastered<br><sub>`v0.1.2` · update 2.0.0 · 60 fps</sub> |
| ![The Legend of Zelda: Breath of the Wild](docs/images/the-legend-of-zelda-breath-of-the-wild.jpg)<br>The Legend of Zelda: Breath of the Wild<br><sub>`v0.4.0` · update 1.9.0 · locked 60 fps outdoors on the AYN Odin 3 (Adreno 830, bundled Turnip A830 `OOT-fix24`, `7.2 ms` GPU in Hyrule Field) (30 on Switch)</sub> | ![The Legend of Zelda: Echoes of Wisdom](docs/images/zelda-echoes-of-wisdom-rp6.png)<br>The Legend of Zelda: Echoes of Wisdom<br><sub>`v0.3.0` · version 1.1.0 · playable on Retroid Pocket 6 with PurpleVK · **work in progress**: minor transparency artifacts around rifts</sub> |
| ![The Legend of Zelda: Tears of the Kingdom](docs/images/the-legend-of-zelda-tears-of-the-kingdom.jpg)<br>The Legend of Zelda: Tears of the Kingdom<br><sub>`v0.3.0` · update 1.4.3 · 30 fps, 60 in caves and shrines · smoothest with a Turnip Vulkan driver · **work in progress**: 60 fps in the open world</sub> | ![The World Ends with You -Final Remix-](docs/images/the-world-ends-with-you-final-remix.jpg)<br>The World Ends with You -Final Remix-<br><sub>`v0.4.0` · base game 1.0.0 · 60 fps · played by touch</sub> |
| ![Tomodachi Life: Living the Dream](docs/images/tomodachi-life-living-the-dream.jpg)<br>Tomodachi Life: Living the Dream<br><sub>`v0.4.0` · update 1.0.4 · 60 fps</sub> | ![UNDER NIGHT IN-BIRTH Exe:Late[cl-r]](docs/images/under-night-in-birth-exe-late-cl-r.jpg)<br>UNDER NIGHT IN-BIRTH Exe:Late[cl-r]<br><sub>`v0.2.0` · update 1.0.3 · 60 fps</sub> |
| ![UNDER NIGHT IN-BIRTH II Sys:Celes](docs/images/under-night-in-birth-ii-sys-celes.jpg)<br>UNDER NIGHT IN-BIRTH II Sys:Celes<br><sub>`v0.2.0` · update 1.42 · 60 fps</sub> | ![Unicorn Overlord](docs/images/unicorn-overlord.jpg)<br>Unicorn Overlord<br><sub>`v0.1.3` · update 1.05 · 60 fps · **boots**: saving and a full battle not tested yet</sub> |
| ![Unpacking](docs/images/unpacking.jpg)<br>Unpacking<br><sub>`v0.1.2` · update 2.01 · 60 fps · played by touch</sub> | ![Untitled Goose Game](docs/images/untitled-goose-game.jpg)<br>Untitled Goose Game<br><sub>`v0.4.0` · update 1.1.2 · 60 fps</sub> |
| ![Viractal: Will You Trust Your Party?](docs/images/viractal.jpg)<br>Viractal: Will You Trust Your Party?<br><sub>`v0.1.0` · update 1.4.5</sub> | ![Xenoblade Chronicles 3](docs/images/xenoblade-chronicles-3.jpg)<br>Xenoblade Chronicles 3<br><sub>`v0.1.0` · update 2.2.0 · 30 fps · **work in progress**: some effects and models don't draw yet</sub> |

The tag (`v0.1.3`) is the latest upstream nx2android version the game was tested on. Older games are not tested again for each release: if a later version breaks one, a patch release fixes it. A tag newer than the [latest release](https://github.com/shirai91/nx2android/releases/latest) is the next release, and the game needs the development checkout until it ships.

A game that is not in this table is not supported yet. The games we look at next, and the ones done: [docs/PORT_CHECKLIST.md](docs/PORT_CHECKLIST.md).

## For players: port a game without programming

1. Download `nup2android-<version>-windows-x64.zip` (Windows), `nup2android-<version>-macos-arm64.zip` (Mac with Apple silicon), `nup2android-<version>-linux-x64.zip` (Linux on a PC) or `nup2android-<version>-linux-arm64.zip` (Linux on ARM) from [Releases](https://github.com/DeathKhan/nup2android/releases), unzip it and start **nup2android** (on a Mac, see [packaging/INSTALL.md](packaging/INSTALL.md#1-start-the-app) first).
2. **Setup** tab: click **Download missing tools** (the Android NDK, the .NET SDK and platform-tools, about 1 GB, from Google and Microsoft). Every line turns green.
3. **Port** tab: choose the folder with the game's NUP container (one `.nup` file holding the base game, update and DLC) and click **Port**.
4. Tick **Install on the device when done** with the device plugged in and USB debugging on, or copy the APK and the data folder yourself.

Pokémon Legends: Arceus and Pokémon Legends: Z-A need the device during the port, even without **Install on the device when done**: their shaders are in Oodle-compressed archives, which the port decodes with the game's own decoder on the device. Have platform-tools (adb) from step 2, and plug in the device with USB debugging on before you click **Port**.

A game played by touch: tick **Touch game** on the Port tab (`--touch`). The on-screen gamepad then starts hidden and every touch but one on the menu button goes to the game; the pause menu shows the gamepad again.

Chinese or Korean text drawn as `???`: choose a TrueType font with those characters as **System font** on the Port tab (`--shared-font`, a single `.ttf`, not a `.ttc`). It goes in the data pack; the tool ships none. The tool's own text entry panel shows those characters in its title and the game's initial text, but its keyboard types only ASCII.

A game that reads system data from the console's firmware (`sysdata` in its profile; Mario Kart 8 Deluxe builds its Mii heads from MiiModel, title 0100000000000802) needs that system data from your own console, which the tool cannot ship and does not decrypt. Put the already-extracted files of each title in a folder named by its title ID (`<folder>/0100000000000802/...`) and give the folder with `--sysdata <folder>` (or `porter config sysdata <folder>` once). Without it the host's empty stand-in is used.

A game slowed by its draw calls in busy scenes: tick **Multithread replay** on the Port tab (`--mt-replay`). The game's Vulkan commands are then recorded on a thread of their own. It stays on until you port the game again without it.

When **Show gamepad** is enabled, using a controller hides the on-screen controls. Touch the screen to bring them back. The draggable menu button stays available even with **Show gamepad** off.

To arrange the on-screen controls, open the pause menu's **Gamepad** tab and choose **Edit layout**: drag a control to move it, pinch or use **− / +** to resize it. **Save** keeps the layout for the next launch and **Cancel** discards your edits. **Snap to grid** (off at first, and remembered) shows a square grid and snaps each control's center to it as you drag.

A controller whose A is the bottom button (Xbox labels, most Android devices' built-in controls) can have its face buttons follow their labels: the **Gamepad** tab's **Face buttons** row switches between **Position** (the Switch's layout, the default) and **Label**. It applies at once, also to the pause menu's own A and B, and each device keeps its own choice.

For Android's Unicode keyboard, port with `--native-keyboard`. It supports composed text, non-Latin scripts and emoji through the system IME, preserves initial text, and applies the guest's UTF-16 length limits. This option requires `javac` and an Android SDK with platform and build-tools (`ANDROID_HOME`). The default APK keeps the existing controller keyboard and does not require Java build tools. Combine `--external-display --native-keyboard` to opt into the native keyboard on an external-screen port; external display alone keeps the controller keyboard. The combined mode still needs runtime qualification over the full-screen phone gamepad.

For the experimental external-screen controller, port from the command line with `--external-display`. The game moves to a connected display and the phone shows the gamepad; the sound menu selects the phone or an external output. This option requires `javac` and an Android SDK with a platform and build-tools (`ANDROID_HOME`). Android 12 or newer uses the saved native layout; Android 10–11 use the fallback controller. Support varies by device and game.

Already have the game on the device for an emulator? The app can read the game's files (its RomFS, most of its size) from that dump's folder instead of a second copy: type the dump's RomFS folder in the app's **RomFS on the device** field (or give it to `--romfs-at`) before you install, which must be the same game version as the port. [packaging/INSTALL.md](packaging/INSTALL.md#the-game-is-already-on-the-device) says how.

A game that crashes with "AllocateAddressRegion … refused (0x1803)" in its log needs more address space: port it again with a larger **Extra address space** on the Port tab (`--alias-headroom` on the command line). [packaging/INSTALL.md](packaging/INSTALL.md#when-something-goes-wrong) says more.

The step-by-step guide is [packaging/INSTALL.md](packaging/INSTALL.md). You need your own game as a NUP container, made from your own Switch's games; the tool never ships or downloads game files, and it reads no keys.

## Saves

The game's pause menu (Game tab) has **Export save** and **Import save**: an export is a folder in `Android/data/<package>/files/saves/` on the device, the save's files as a console's save tools copy them, so a save from a console imports the same way. The app's **Saves** tab moves them between the device and the PC.

An import replaces the save the game has; the app exports that one first on the device (a folder ending `-before-import`). Uninstalling the app deletes its saves and its exports: copy them to the PC first.

## For developers

Running from the repository, the command line, the repository layout, building the bundle, tests and commit messages: [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md). How it is put together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Game files

This tool reads one format only: the NUP container, whose game files are already plain. It has no key handling, no decryption code and no de-obfuscation code, and it cannot read NSP, XCI, NSZ or XCZ packages. A game whose own archives are encrypted or scrambled inside the NUP is not read past that point. This repository and its releases contain no keys, no game files and nothing extracted from them, and the tool never downloads either. Make the NUP from your own games, and don't share it or the APKs and data packs built from it.

Nintendo's takedown notices so far have gone to whoever hosts a project (13 Switch emulator repositories on GitHub in February 2026), not to players. Whether making a NUP from your own games for your own use is allowed depends on where you live.

## License

MIT, as nxnative (see `nxnative/LICENSE`). Third-party code keeps its own license.
