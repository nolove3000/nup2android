# The port: a game as one NUP container (already decrypted files: no keys are read and nothing is decrypted) + the game's profile → <App>.apk and <App>-data/ (docs/ARCHITECTURE.md "The port").
# The steps every platform shares are upstream's (porter.upstream.nsp: scan, extraction, the shader split, stage reuse, progress); the Android ones are here:
# the rewrite for DM_TARGET=android, the Vulkan shader bundle, the host built with the player's NDK, the APK, the data pack and the install.
# Work files go where upstream's NSP script puts them, <game folder>/<title ID>_build/ (extract/, aoc/, shader/, logs/ are shared with an iOS build of the same folder),
# with the Android ones in its android/ folder.
import hashlib, importlib.util, json, os, re, shutil, sys, traceback
from dataclasses import dataclass, field
from pathlib import Path

from porter import config, datapack, fpslocker, install, paths, profiles, product_cache, toolchain
from porter.adb import NO_ADB, Adb, AdbError
from porter.paths import DM, NXNATIVE, bundled_driver
from porter.upstream import BuildError, PROG, android_profile, game, nacp, nsp, profile_guess, say, trinity, uepak

PY = sys.executable
# The overlay's font (Port.ui_font)
UI_FONT = DM / 'third_party/fusion-pixel-font/fusion-pixel-12px-proportional-zh_tw.nxpf'


def ui_font_assets():   # {name under assets/: file}: the overlay's font and its license files (Port.ui_font; porter host puts them in an APK ported before them)
    d = UI_FONT.parent
    return {'font/ui.bin': UI_FONT, **{f'font/{f.relative_to(d).as_posix()}': f for f in sorted(p for p in d.rglob('*.txt'))}}
# The letters of the button-icon font (make_ext_font.py knocks them out of the icons): a bold system font of the machine that ports, never shipped in the repository
LETTER_FONTS = [f'{os.environ.get("WINDIR", "C:/Windows")}/Fonts/{f}' for f in ('ARLRDBD.TTF', 'arialbd.ttf')] + [
    '/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/TTF/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/liberation/LiberationSans-Bold.ttf', '/usr/share/fonts/noto/NotoSans-Bold.ttf']   # after DejaVu: a machine that has both keeps the font (and its cache key) it had


@dataclass
class Options:
    folder: Path                       # the game's NUP container (a .nup file: the base game, its updates and DLC), or the folder holding it
    out: Path = None                   # where the APK and the data pack go (default: the game folder)
    version: str = ''                  # v<N> to pack (default: the newest in the folder)
    language: str = ''                 # a code or a name (default: English)
    app_name: str = ''                 # the launcher label (default: the game's name in its control data)
    install: bool = False              # install on the device after packing
    device: str = ''                   # adb serial
    replace_signer: bool = False       # uninstall an app of the same package signed with another key
    debug: bool = False                # a development build: debug information, debuggable, DM_CTL
    experimental: bool = False         # a game not ported to Android yet: a provisional profile from upstream's survey (or a copy of its iOS profile), status experimental
    package: str = ''                  # the app's package instead of the profile's (a test install beside another build of the game)
    fps60: bool = False                # 60 fps: the profile's own frame-rate cap, else the build's FPSLocker-Warehouse config (porter/fpslocker.py)
    vulkan_driver: Path = None         # an arm64 Vulkan driver (Mesa's Turnip) packed in the APK and used instead of the system's (DM_VK_DRIVER, dm/android/gfx_vk_core.c)
    shared_font: Path = None           # a TrueType font packed as the system's shared fonts, instead of the device's Roboto (DM_SHARED_FONT, dm/host/hle_sdk16.c)
    sysdata: Path = None               # a folder of the player's system data titles as plain files, <title ID>/..., for the profile's sysdata titles (copy_sysdata; DM_SYSDATA, dm/host/hle_fs.c)
    mt_replay: bool = False            # multithread replay: DM_VK_MT_REPLAY=1 in env.txt (dm/android/gfx_vk_dq.c), after the profile's env rows
    touch: bool = False                # a game played by touch: the on-screen gamepad starts hidden (TOUCH_SETTINGS), so it takes none of the game's touches
    native_keyboard: bool = False      # optional Unicode Android IME (requires SDK/JDK)
    external_display: bool = False     # compile the optional external-screen activity with the Android SDK
    vercode_offset: int = 0            # added to the APK's versionCode: a rebuild of the same game version installs over a build with a higher one (version_code)
    alias_headroom: int = None         # GB more alias region (alias_headroom); None: ALIAS_HEADROOM for a version the profile was not brought up on, none for one it was
    romfs_at: str = None               # with install: the folder on the device the app reads the RomFS from (porter/install.py), 'app' for its files folder; None: as the device has it
    romfs_push: bool = False           # with romfs_at: push the pack's RomFS into that folder first
    jobs: int = field(default_factory=lambda: os.cpu_count() or 8)
    vulkan_depth_remap: bool = False   # convert a GL-depth game's Vulkan shaders for devices without depth clip control


# --vulkan-driver: libadrenotools and its hooks (dm/android/build.py --adrenotools, from dm/third_party/libadrenotools), which load the driver for the app
# (gfx_vk_core.c vk_init); the APK carries them beside it
ADRENOTOOLS_LIBS = ('libadrenotools.so', 'libhook_impl.so', 'libmain_hook.so', 'libfile_redirect_hook.so', 'libgsl_alloc_hook.so')


def driver_lib_name(path):
    """The name --vulkan-driver's library gets in the APK: the package manager extracts only lib*.so from lib/<abi>/, so a driver named otherwise (Mr Purple's
    Turnip T30 is vulkan.purple.so, other Turnip builds vulkan.freedreno.so) never reached the app's library folder, and adrenotools fell back to the system's driver"""
    name = Path(path).name
    return name if name.startswith('lib') else f'lib{name}'


def app_stem(g, name):   # the file name of the APK and the data pack: the profile's iOS IPA name without .ipa (NeoTheWorldEndsWithYou)
    ipa = g.get('ipa') or nsp.ipa_name(name, g.title_id)
    return ipa[:-4] if ipa.endswith('.ipa') else ipa


# --touch: the pause menu's first-launch defaults for a game played by touch. The gamepad's controls take every touch that goes down on them or near them (front_android.c ctl_at,
# overlay_layout.h ov_reach: about a quarter of a tablet's screen, at its sides); hidden, only the menu button does and every other touch is the game's, in both modes (hle_hid.c
# touch_on). As Unpacking's profile (setting overlay=0); the pause menu's Gamepad item shows it again, and a controller works either way
TOUCH_SETTINGS = {'overlay': '0'}

VERCODE_OFFSET_MAX = 65535   # Switch versions are 65536 apart (v65536, v131072): a rebuild of one, offset by this much at most, stays below the next one's port


def version_code(ver, offset=0):
    """The APK's versionCode: the Switch version number (v196608 → 196609), so an update of the game installs over the base game's port. Android installs an APK over one
    with the same versionCode, never over a higher one (INSTALL_FAILED_VERSION_DOWNGRADE): offset (porter port --vercode-offset) lifts a rebuild above a build already on
    the device (an earlier rebuild with an offset, a port of a later version) and keeps its saves, where an uninstall deletes them"""
    if not 0 <= offset <= VERCODE_OFFSET_MAX: raise BuildError(f'the versionCode offset must be 0 to {VERCODE_OFFSET_MAX} (the next game version\'s port must stay above it): {offset}')
    return nsp.vnum(ver) + 1 + offset


ALIAS_HEADROOM, ALIAS_HEADROOM_MAX = 8 << 30, 48   # the automatic headroom (bytes); the most --alias-headroom takes (GB: a 64 GB block with Engage's 5 GB layout)
def alias_headroom_gb(gb):   # --alias-headroom checked: None (automatic) or 0 .. ALIAS_HEADROOM_MAX GB
    if gb is not None and not 0 <= gb <= ALIAS_HEADROOM_MAX: raise BuildError(f'--alias-headroom {gb}: give 0 to {ALIAS_HEADROOM_MAX} GB')
    return gb
ALIAS_HINT = ('if it still crashes after "[RED] [mem] AllocateAddressRegion … refused" (0x1803), port again with a larger --alias-headroom '
              '(the Port tab\'s Extra address space)')


def alias_headroom(tsv, gb=None):
    """A profile's guest block for a game whose profile declares virtual address memory (a sys_resource row, not 0): mem_alias and mem_reserve grow by gb GB (None: ALIAS_HEADROOM,
    which a derived profile gets; the player's --alias-headroom, for any port), so the heap (the rest of the block, hle_svc.c mem_init) stays as it is. Such a game takes its
    memory as address regions in the alias region, and how it does depends on its build: the profile's alias region was sized for the tested build. Donkey Kong Country Returns HD on the Y700 (GitHub issue #26): update 1.1.0 reserves about 1.8 GB of regions, up to
    +2.75 GB of the 4.375 GB alias region; its base game v0 (main 8ac516e8…) first hands pool − used to a StandardAllocator as one 3.14 GB region, which 1.1.0 does not, and then
    reserves Unity's regions above it. In the 4.375 GB region it was refused (0x1803) a few seconds in and crashed at main+0x829630; with 1 GB more it crashed in the opening movie at
    +5.37 GB. Unity frees regions and makes new ones higher up, so the highest address keeps rising above the bytes reserved (4.8 GB): +6.26 GB after the movie, +7.01 GB in 1-1,
    and below +7.25 GB from there to 22 minutes of play with 8 GB more, at 60 fps. A profile without the row (the host then reports 32 MB) is older than the key, and its games set
    a heap; it is left as it is. The Android host reserves the block with MAP_NORESERVE, so the address space costs no memory (Xenoblade Chronicles 3 runs in a 64 GB alias region).
    → (old alias, new alias), or None when the profile is left as it is (gb 0 too)"""
    add = ALIAS_HEADROOM if gb is None else gb << 30
    lines = tsv.read_text(encoding='utf-8').splitlines()
    rows = {l.split('\t', 1)[0]: i for i, l in enumerate(lines) if '\t' in l and not l.startswith('#')}
    val = lambda k, d=None: int(lines[rows[k]].split('\t')[1], 0) if k in rows else d
    if not add or not val('sys_resource', 0) or 'mem_alias' not in rows or 'mem_reserve' not in rows: return None
    alias, reserve = val('mem_alias'), val('mem_reserve')
    lines[rows['mem_alias']], lines[rows['mem_reserve']] = f'mem_alias\t{alias + add:#x}', f'mem_reserve\t{reserve + add:#x}'
    lines.insert(min(rows['mem_alias'], rows['mem_reserve']), f'# porter: {add >> 30} GB more alias region than the tested build\'s ({alias:#x}), and the block with it, for this build\'s address regions')
    tsv.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return alias, alias + add


def registered_patches():
    """{build ID: (the file, [the reason of each patch])} of the files the rewriter loads (patch_nso.py "Registered patches": dm/tools/sdk_patches.py and the profiles' patches.py;
    CUTS and OBS by their reasons, FRAME_STEP as its stubs)"""
    out = {}
    for n, p in enumerate([DM / 'tools/sdk_patches.py'] + sorted((DM / 'games').glob('*/patches.py'))):
        spec = importlib.util.spec_from_file_location(f'porter_patches_{n}', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        rel = p.relative_to(DM.parent).as_posix()
        for kind in ('CUTS', 'OBS', 'FRAME_STEP'):
            for bid, v in getattr(m, kind, {}).items(): out.setdefault(bid, (rel, []))[1].extend(['frame step stubs'] if kind == 'FRAME_STEP' else [x[3] for x in v])
    return out


def lost_patches(builds, exefs, mods, table=None):
    """The modules of a derived port whose build has no registered patch while the profile's tested builds of it have some: the rewriter applies a module's patches by its build ID
    only, so the module runs without them. Unpacking's base game v0 ships sdk 2d369d99… (no cuts until GitHub issue #26) where update 2.01's sdk 357efc19… has the node-area and
    1 GB alignment cuts, without which Unity's camera target got no address region and the title was white. → ['<module> build … is not the tested …: …'], one per module"""
    table = registered_patches() if table is None else table
    out = []
    for m in mods:
        if not (exefs / m).is_file(): continue
        bid, tested = nsp.build_id(exefs / m), sorted({b[m] for b in builds.values() if b.get(m)})
        lost = [(t, *table[t]) for t in tested if t in table]
        if bid in tested or bid in table or not lost: continue
        why = '; '.join(f'{f}: ' + ', '.join(dict.fromkeys(r.split(':')[0] for r in rs)) for _, f, rs in lost)
        out.append(f'{m} build {bid[:8]}… is not the tested {", ".join(t[:8] + "…" for t in tested)} and has none of its {sum(len(rs) for _, _, rs in lost)} registered patches ({why})')
    return out


def scan(folder, want=None):
    """The game of a NUP container (the file, or the folder holding it): its packages are read in place. Nothing else is read: encrypted packages (NSP / XCI / NSZ / XCZ)
    are refused by name, as this tool has no key handling and no decryption"""
    folder = Path(folder)
    nup = nsp.nup_file(folder)
    if nup: return nsp.scan_nup(nup, want)
    enc = nsp.files_with_suffix(folder, *nsp.PACKAGE_SUFFIXES) if folder.is_dir() else [folder]
    raise BuildError((f'{enc[0].name}: encrypted packages (NSP / XCI / NSZ / XCZ) are not supported' if enc else f'no NUP container (a .nup file) in {folder}')
                     + ': nup2android ports a game from one NUP container, which holds its files already decrypted')


def unpack_romfs_image(d):
    """nxnative's extraction writes the RomFS as one image (RomFS.img, dm/tools/romfs_image.py: header, the files' bytes, then the index), which its hosts mount in place
    (hle_fs.c). The Android pack, porter install and the device decode of Oodle archives read a RomFS folder (datapack.py, front_android.c DM_ROMFS = files/RomFS), so the image is
    unpacked into RomFS/ beside the modules and removed; a later run finds the folder (the extract stage's fresh test) and skips the extraction.
    TODO(upsync): ship the image itself, as iOS does: hle_fs.c mounts a file named by DM_ROMFS, and one 6 GB file pushes faster through the adb shim than 18,000 small ones"""
    import romfs_image
    img, out, tmp = d / 'RomFS.img', d / 'RomFS', d / 'RomFS.unpack'
    if not img.is_file(): return
    PROG.stage(f'unpack {d.name} RomFS')
    idx = romfs_image.read_index(img)
    if tmp.exists(): shutil.rmtree(tmp)
    files = sorted((off, size, path) for path, (isdir, off, size) in idx.items() if not isdir)
    for path, (isdir, _, _) in idx.items():
        if isdir: (tmp / path).mkdir(parents=True, exist_ok=True)
    with open(img, 'rb') as f:
        for off, size, path in files:   # in image order: one sequential read of the 6 GB
            dst = tmp / path; dst.parent.mkdir(parents=True, exist_ok=True)
            f.seek(off); left = size
            with open(dst, 'wb') as o:
                while left:
                    chunk = f.read(min(left, 1 << 24)); o.write(chunk); left -= len(chunk)
                    if not chunk: raise BuildError(f'{img.name} is cut short at {path}')
    if out.exists(): shutil.rmtree(out)
    tmp.rename(out); img.unlink()
    PROG.end(f'{len(files):,} files')


def inspect(folder):
    """What a game's NUP holds, without extracting anything: the GUI's game card and `porter inspect`"""
    app, fam = scan(folder)
    g, ap = profiles.by_title(app)
    info = dict(title_id=f'{app:016X}', base=fam['base'].name if fam['base'] is not None else None, nup=fam['nup'].path.name if fam.get('nup') else None, updates=[{'version': f'v{v}' if v is not None else None, 'file': p.name} for v, p in fam['updates']],
                dlc=[{'title_id': f'{t:016X}', 'file': p.name} for t, _, p in fam['dlc']], profile=None, android=None, versions=[], pack=None, supported=False, reason='',
                compressed=[])
    info['experimental'] = not (g and ap)   # a port can still be tried: porter port --experimental
    if not g:
        info['reason'] = f'no game profile for {app:016X}: this game is not supported yet (an experimental port surveys it and guesses a profile; it may not start)'
        return info
    builds = g.builds()
    have = nsp.nsp_versions(fam)
    pack = max(have, key=nsp.vnum)
    info.update(profile=g.id, name=g.get('name', g.id), versions=sorted(have, key=nsp.vnum), pack=pack,
                registered={v: b.get('display', '') for v, b in builds.items()}, derived=pack not in builds)
    if not ap:
        info['reason'] = f'{g.get("name", g.id)} has a game profile (iOS) but is not ported to Android yet (an experimental port tries it with that profile)'
        return info
    info.update(android=profiles.entry(g, ap).as_dict(), supported=True)
    if ap.status == 'wip': info['reason'] = f'{g.get("name", g.id)} is a work in progress: it plays, but parts of it are missing (the Games table in README.md says which)'
    if pack not in builds:
        info['reason'] = (info['reason'] + '; ' if info['reason'] else '') + f'{pack} is not a version the profile was brought up on ({", ".join(builds)}): it is packed from a derived profile, without that version\'s fixes'
    return info


def build_translator(dotnet, out, log, env):
    """Build the Android compiler from source, with isolated intermediates and
    a SHA256 manifest, for the developer shader builds (devtools/build_shader_bundle.py; the porter builds its own: Port.translator);
    the separate Mac pinned compiler/Metal lock is not changed."""
    src = DM / 'gfx/tools/dmsh_xlate'; ryu = DM / 'third_party/ryujinx'
    files = sorted([*src.glob('*.cs'), *src.glob('*.csproj'), *ryu.glob('*.props')] + [p for p in (ryu / 'src').rglob('*') if p.suffix in ('.cs', '.csproj', '.props')
                                                                                     and not {'bin', 'obj'} & set(p.relative_to(ryu).parts)])
    key = nsp.fingerprint(('files', files), ('cmd', [str(dotnet), '--version']), env=env)
    out = Path(out); kf = out.with_name('dmsh_xlate.key'); dll = out / 'dmsh_xlate.dll'
    modules = ('dmsh_xlate.dll', 'Ryujinx.Graphics.Shader.dll', 'Ryujinx.Common.dll', 'Spv.Generator.dll')
    def stamped():
        # The shader cache keys the actual compiler binaries as well as their
        # source/SDK inputs; the manifest makes a bundle's compiler reviewable.
        hashes = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in modules}
        tool_key = nsp.fingerprint(key, ('files', [out / name for name in modules]))
        (out / 'build-manifest.json').write_text(json.dumps({'source_key': key, 'tool_key': tool_key, 'sha256': hashes}, indent=2) + '\n')
        return dll, tool_key
    if all((out / name).is_file() for name in modules) and nsp.reused(kf, key) is not None: return stamped()
    tmp = out.with_name('dmsh_xlate.partial'); artifacts = out.with_name('dmsh_xlate.artifacts')
    nsp.rmtree(tmp); nsp.rmtree(kf)
    try:
        # Keep obj/bin out of the source checkout (also works in a packaged,
        # read-only source tree). NX2A_HOME may place the cache under dist.
        nsp.run([dotnet, 'build', src, '-c', 'Release', '-o', tmp, '--artifacts-path', artifacts,
                 '-p:GeneratePackageOnBuild=false', '-nologo', '-v', 'quiet'], log, env=env)
        if not all((tmp / name).is_file() for name in modules):
            raise BuildError(f'the translator build is incomplete (see {log})')
        nsp.swap_in(tmp, out); kf.write_text(f'{key}\n')
    finally: nsp.rmtree(artifacts)
    return stamped()


class Port:
    def __init__(self, opts):
        self.o = opts
        self.cfg = config.load()
        self.result = {}

    # ---- the whole port ----
    def run(self):
        try: return self._run()
        except (BuildError, KeyboardInterrupt): raise
        except Exception:   # a bug: the whole traceback goes into the build folder's logs, which a bug report zips (the GUI shows only its last line; issue #161 had just "KeyError: 6")
            work = getattr(self, 'work', None)
            if work:
                try:
                    (work / 'logs').mkdir(parents=True, exist_ok=True)
                    (work / 'logs' / 'crash.log').write_text(traceback.format_exc(), encoding='utf-8')
                    say(f'[RED] porter stopped on an error it does not expect; the traceback is in {work / "logs" / "crash.log"} (add it to a bug report)')
                except OSError: pass
            raise

    def _run(self):
        o = self.o
        o.folder = Path(o.folder).expanduser().resolve()
        if not (o.folder.is_dir() or (o.folder.is_file() and o.folder.suffix.lower() == '.nup')): raise BuildError(f'not a folder or a NUP file: {o.folder}')
        self.nup = nsp.nup_file(o.folder)   # the game as a NUP container (scripts/pack_nup.py): read in place
        version_code('v0', o.vercode_offset); alias_headroom_gb(o.alias_headroom)   # an offset or headroom out of range fails now, not after the shaders
        self.force_system_driver = False
        if o.vulkan_driver:
            raw_drv = str(o.vulkan_driver).strip()
            if raw_drv.lower() in ('system', 'none'):
                self.force_system_driver = True
                o.vulkan_driver = None
            elif raw_drv.lower() == 'bundled' or (not Path(raw_drv).expanduser().exists() and bundled_driver(raw_drv)):
                bd = bundled_driver() if raw_drv.lower() == 'bundled' else bundled_driver(raw_drv)
                if not bd: raise BuildError(f'--vulkan-driver: bundled driver {raw_drv!r} not found in drivers/')
                o.vulkan_driver = bd.resolve()
            else:
                o.vulkan_driver = Path(raw_drv).expanduser().resolve()
                if not o.vulkan_driver.is_file() or o.vulkan_driver.suffix != '.so': raise BuildError(f'--vulkan-driver: not a .so library: {o.vulkan_driver}')
        if o.shared_font:
            o.shared_font = Path(o.shared_font).expanduser().resolve()
            if not o.shared_font.is_file() or o.shared_font.suffix.lower() != '.ttf': raise BuildError(f'--shared-font: not a .ttf font: {o.shared_font}')
        if sd := o.sysdata or self.cfg.get('sysdata'):
            o.sysdata = Path(sd).expanduser().resolve()
            if not o.sysdata.is_dir(): raise BuildError(f'--sysdata: not a folder: {o.sysdata}')
        try: self.tools = toolchain.require(self.cfg, adb=o.install)
        except toolchain.ToolError as e: raise BuildError(str(e)) from e
        o.out = Path(o.out or self.cfg.get('out') or (o.folder.parent if o.folder.is_file() else o.folder)).expanduser().resolve()   # (a .nup given in place of its folder: beside it)
        # the chosen dotnet first on PATH, in this process too: Windows finds a program by the parent's PATH, not the one passed to the child (upstream runs `dotnet` by name)
        os.environ['PATH'] = os.pathsep.join([str(self.tools['dotnet'].parent), os.environ.get('PATH', '')])
        os.environ['DOTNET_ROOT'] = str(toolchain.dotnet_root(self.tools['dotnet']))   # where the shader translator's apphost looks for the runtime (else the system's, which may lack .NET 10)
        # PYTHONUTF8: the engine's tools write their tables with open() and no encoding, which is the ANSI code page on Windows (shader_split.py's "→" failed)
        self.env = dict(os.environ, J=str(o.jobs), PYTHONIOENCODING='utf-8', PYTHONUTF8='1', DOTNET_CLI_TELEMETRY_OPTOUT='1')

        self.inputs()
        PROG.plan(len(self.versions) + bool(self.fam['dlc']) + bool(o.sysdata and self.ap.sysdata) + bool(o.fps60) + 6 + bool(o.install))   # the versions, the DLC, the system data, 60 fps, rewrite / split / Vulkan shaders / host / APK / data, install (unpack adds its own)
        self.extract()
        self.check_graphics()
        self.fps_unlock()
        self.rewrite()
        if o.install: self.pull_captures()
        self.shaders()
        self.host()
        self.apk()
        self.data()
        if o.install: self.install()
        nsp.rmtree(self.work / 'tmp')
        self.result.update(title_id=self.g.id, name=self.app_name, package=self.package, version=self.pkg_ver, display=self.display, language=self.lang,
                           status=self.ap.status, derived=bool(self.derived), installed=bool(o.install))
        say(f'done: {self.result["apk"]} and {self.result["data"]}')
        if self.derived: say(f'[RED] {self.derived}: the port is built from a derived profile and may not run as the profile\'s tested version does'
                             + (f'; {self.derived_mem}' if self.derived_mem else ''))
        if self.derived_shaders: say(f'{self.derived_shaders}: the shader tables were made from this folder\'s files (a shader-only derived profile; the registered module fixes and settings are preserved)')
        for x in self.lost: say(f'[RED] {x}')
        return self.result

    # ---- inputs: the folder's games and versions, the profile, the version to pack ----
    def inputs(self):
        o = self.o
        say(f'game folder: {o.folder}')
        self.app, self.fam = scan(self.nup or o.folder, getattr(o, 'title_id', None))   # the container _run found: the folder is not searched a second time
        if o.folder.is_file(): o.folder = o.folder.parent   # a .nup given in place of its folder: the build folder and the output go beside it
        if self.fam.get('nup'):
            say(f'a NUP: {self.nup.name}, {len(self.fam["updates"])} update(s), {len(self.fam["dlc"])} DLC')
            if self.fam['base'] is None: say(nsp.pack_nup.NO_BASE)
        tid = f'{self.app:016X}'
        self.work = o.folder / f'{tid}_build'
        g, ap = profiles.by_title(self.app)
        self.provisional = False
        if not (g and ap):
            what = f'no game profile for {tid}' if not g else f'{g.get("name", g.id)} ({g.id}) has a game profile but is not ported to Android yet (no android.tsv in {g.dir})'
            if not o.experimental: raise BuildError(f'{what}: --experimental tries it anyway (profiles: `porter profiles`)')
            g, ap = self.experimental_profile(g, tid)
        self.g, self.ap = g, ap
        self.package = o.package or ap.package
        if not re.fullmatch(r'[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+', self.package): raise BuildError(f'not a package name: {self.package}')
        say(f'game profile: {g.id} {g.get("name", "")} (Android: {ap.status}' + (f', tested on {ap.tested}' if ap.tested else '') + ')')
        if not self.o.vulkan_driver and not self.force_system_driver and ap.driver:
            bd = bundled_driver(ap.driver)
            if bd:
                self.o.vulkan_driver = bd.resolve()
                say(f'Vulkan driver: bundled {ap.driver} ({bd.name}; pass --vulkan-driver system for the device\'s own)')
        builds, need = g.builds(), g.words('shader_versions')
        have = nsp.nsp_versions(self.fam)
        self.derived, self.derived_mem, self.derived_shaders, self.lost = '', '', '', []
        if self.provisional:   # the version the survey saw
            self.pkg_ver = o.version or g.get('package')
            if self.pkg_ver not in builds: raise BuildError(f'the version to pack must be one the provisional profile registers: {", ".join(builds)}')
        else:
            self.pkg_ver = o.version or max(have, key=nsp.vnum)
            if self.pkg_ver not in have: raise BuildError(f'the version to pack ({self.pkg_ver}) is not in the folder, which holds {", ".join(sorted(have, key=nsp.vnum))}')
            if self.pkg_ver not in builds: self.derived = f'{self.pkg_ver} is not a version game profile {g.id} registers ({", ".join(f"{v} {b["display"]}" for v, b in builds.items())})'
            elif not all(v in have for v in need): self.derived = f'the folder has no {", ".join(v for v in need if v not in have)}, whose files the profile\'s shader tables were made from'
            if self.derived: say(f'{self.derived}: packing {self.pkg_ver} from a profile derived from it')
        self.versions = [self.pkg_ver] if self.derived else need + ([self.pkg_ver] if self.pkg_ver not in need else [])
        self.have = have
        self.check_space()
        self.aw = self.work / 'android'; self.logs = self.work / 'logs'
        for d in (self.aw, self.logs, self.work / 'tmp'): d.mkdir(parents=True, exist_ok=True)
        # DM_GAME picks the profile for every tool; WORK keeps their temporary folders inside the build folder (the shader translator writes thousands of files)
        self.env.update(DM_GAME=g.id, DM_ROOT=str(self.work), WORK=str(self.work / 'tmp'))

    def check_space(self):
        """Stop before extracting when the game folder's drive cannot hold the port: a build folder takes about 1 to 2 times the game files (NEO 7.0 GB of 6.8,
        Viractal 2.7 of 1.4), less what an earlier port left there, plus a margin"""
        game = self.nup.stat().st_size
        built = sum(f.stat().st_size for f in self.work.rglob('*') if f.is_file()) if self.work.is_dir() else 0
        need, free = max(0, 2 * game - built) + 2**30, shutil.disk_usage(self.o.folder).free
        if free < need: raise BuildError(f'not enough disk space on {self.o.folder.anchor}: the port needs about {need / 2**30:.1f} GB more, {free / 2**30:.1f} GB is free')

    def use_profile_dir(self, pdir, first):   # every tool finds the game's profile in pdir (game.py DM_GAMES_DIR; first: before dm/games)
        dirs = [str(pdir)] + [d for d in os.environ.get('DM_GAMES_DIR', '').split(os.pathsep) if d and d != str(pdir)]
        self.env['DM_GAMES_DIR'] = os.environ['DM_GAMES_DIR'] = os.pathsep.join(dirs)
        if first: self.env['DM_GAMES_FIRST'] = os.environ['DM_GAMES_FIRST'] = '1'

    def experimental_profile(self, g, tid):
        """A profile for a game not ported to Android, in <build folder>/profile/<id>/ (outside the repository): upstream's survey and provisional profile when the game has
        none (scripts/build_ipa_from_nsp.py survey / write_profile, dm/games/profile_guess.py), or a copy of its iOS profile; plus an android.tsv with status experimental.
        A game brought up this way gets its profile into dm/games by hand (docs/ARCHITECTURE.md "Adding a game")"""
        pdir = self.work / 'profile'; d = pdir / tid
        if g is None:
            if (d / 'game.tsv').is_file():
                nsp.require_64bit(self.o.folder / f'{tid}_survey/extract/ExeFS', f'{tid}')   # a provisional profile an older porter wrote for a 32-bit game (issue #161)
                say(f'no game profile for {tid}: reusing the provisional profile from the last run ({d}; delete it to survey again)')
            else:
                facts = nsp.survey(self.o.folder, self.app, self.fam, NXNATIVE, PY, self.env)   # the survey reads the container's packages in place (survey_nup)
                facts['survey'] = f'<NSP folder>/{tid}_survey/survey.md'
                nsp.write_profile(d, self.app, facts)
            self.provisional = True
            say('[RED] provisional game profile: values guessed from the survey, the game may not start')
        elif not (d / 'game.tsv').is_file() or (g.dir / 'game.tsv').stat().st_mtime > (d / 'game.tsv').stat().st_mtime:   # the iOS profile as it is now
            nsp.rmtree(d); shutil.copytree(g.dir, d, ignore=shutil.ignore_patterns('patches.py', '__pycache__'))   # patches.py stays in dm/games, where patch_nso.py finds it
        if not (d / 'android.tsv').is_file():
            if tid.upper().startswith('0400'):
                g_tmp = game.Game(d)
                ups = game.upscaler_keys(g_tmp)
                ups_row = f'env\tDM_VK_UPSCALER_CS={",".join(ups)}\nenv\tDM_VK_UPSCALER_FILTER=sgsr\n' if ups else ''
                (d / 'android.tsv').write_text(
                    f'# Written by porter for an experimental Switch 2 port (Turnip A830 + verified zero-cut defaults)\n'
                    f'status\texperimental\npackage\torg.nx2a.t{tid.lower()}\norientation\tlandscape\n'
                    f'driver\tturnip-a830\nsetting\tdocked=0\nsetting\toverlay=1\nsetting\trumble=1\nsetting\tfps=1\n'
                    f'env\tDM_NVN_ASYNC=1\nenv\tDM_NVN_LOGICAL_QUEUES=auto\nenv\tDM_VK_EVENT_GATE=1\n'
                    f'env\tDM_NVN_ENQ_FAST=2\nenv\tDM_ADAPTIVE_FPS=0\nenv\tDM_PAD_LABELS=1\nenv\tDM_PIN_REPLAY=prime\n'
                    f'env\tDM_VK_MT_REPLAY=2\nenv\tDM_VK_XUBO=1\nenv\tDM_VK_TABLE_FAST_DRAW=1\nenv\tDM_VK_FAST_STORAGE=1\n'
                    f'env\tDM_VK_VB_BATCH=1\nenv\tDM_VK_POOL_SVM=1\nenv\tDM_VK_POOL_PREFETCH=1\n'
                    f'env\tDM_VK_PRESENT_MODE=mailbox\nenv\tDM_VK_PACE=0\nenv\tDM_VK_XREAD_PRESENT=1\nenv\tDM_VK_ROT_DIRECT=1\n'
                    f'env\tDM_VK_CB_DRAWS=512\nenv\tDM_VK_IDLE_CUT=16\nenv\tDM_VK_IDLE_FEED=4\n'
                    f'env\tDM_VK_CS_NARROW_BAR=3\nenv\tDM_VK_BAR_NARROW=5\nenv\tDM_VK_BAR_OPT=3\n'
                    f'env\tDM_VK_PASS_BAR_DEDUP=2\nenv\tDM_VK_ORDER_KEEP=0x27\nenv\tDM_SPV_PACK96=1\n'
                    f'env\tDM_VK_PCACHE_SAVE_RSS_MB=9000\nenv\tDM_GPU_FLOOR_AUTO=1\nenv\tDM_GPU_FLOOR_HOLD=1\n'
                    f'{ups_row}'
                    f'env\tTU_DEBUG=hiprio,nocb,sysmem\nenv\tTU_X_SYSMEM_LEAN=1\n'
                    f'env\tIR3_X_HALFSPILL=2\nenv\tIR3_X_NO_TXS_PREAMBLE=1\nenv\tIR3_X_NOVEC_CS=1\nenv\tIR3_X_NOVEC_FS=1\n'
                    f'env\tIR3_X_SINK_ALL=2\nenv\tIR3_X_FAST_NAN=1\nenv\tIR3_X_SSBO_FOLD=1\nenv\tIR3_X_MUL_OFFSET=1\n'
                    f'env\tIR3_X_LOWBIT_ADD=2\nenv\tIR3_X_CAS_LICM=2\nenv\tIR3_X_SHFL_LDS=1\nenv\tIR3_X_MATERIAL_VECTORIZE=1\n'
                    f'env\tIR3_X_DIVLOD_DEDUP=2\nenv\tIR3_X_CUBEMAP_FUSE=1\nenv\tIR3_X_3D_LOD0=1\nenv\tIR3_X_UBO_ALIGN=2\n'
                    f'env\tIR3_X_SUBWARP_REDUCE=1\nenv\tIR3_X_UBO_COALESCE=1\nenv\tIR3_X_SUBWARP_SHFL=1\nenv\tIR3_X_FTZ_ELIDE=1\n'
                    f'env\tIR3_X_WAVE_OPT=3\nenv\tIR3_X_UBO_CONST_KEEP=1\nenv\tIR3_X_PRIVATE_LDS=1\nenv\tIR3_X_SQRT_FROM_RSQ=2\n'
                    f'env\tIR3_X_BYTE_REPACK=1\nenv\tIR3_X_TILE_OPT=31\nenv\tIR3_X_ATOMIC_ZEROSKIP=1\n'
                    f'env\tIR3_X_SCHED_READY_PRIO=1\nenv\tIR3_X_FS_SAM_HOIST=1\nenv\tIR3_X_SAM_CLUSTER=3\nenv\tIR3_X_POSTSCHED=1\n',
                    encoding='utf-8')
            else:
                (d / 'android.tsv').write_text(f'# Written by porter for an experimental port: the game has not been brought up on Android\nstatus\texperimental\n'
                                              f'package\torg.nx2a.t{tid.lower()}\norientation\tlandscape\n', encoding='utf-8')
        self.use_profile_dir(pdir, first=True)
        g = game.load(tid)
        return g, android_profile.AndroidProfile(g)

    # ---- extract: each version the shaders come from, the DLC ----
    def extract(self):
        g = self.g
        picks = nsp.pick_nsps(self.fam, self.have, self.versions)
        ex = self.work / 'extract'; ex.mkdir(parents=True, exist_ok=True)
        fresh = lambda v: (ex / v / 'ExeFS/main').exists() and (ex / v / 'RomFS' / g.get('romfs_marker')).exists()   # the reuse test, on the unpacked folder
        n = self.fam['nup']
        need = sum(n.tree_bytes(nsp.pack_nup.romfs_of(u or b, b)) for b, u in picks.values()) * 2 / 2**30 + 6   # the image, then its unpacked folder
        if nsp.free_gb(self.work) < need and not all(fresh(v) for v in self.versions): raise BuildError(f'less than {need:.0f} GB free on the volume of {self.work}')
        self.dirs = {ver: ex / ver if fresh(ver) else nsp.extract_nup(ex, ver, picks[ver][1] or picks[ver][0], picks[ver][0], self.app, n) for ver in self.versions}
        for d in self.dirs.values(): unpack_romfs_image(d)
        for d in self.dirs.values(): nsp.require_64bit(d / 'ExeFS', f'{g.get("name", g.id)} ({g.id})')
        self.extract_checked(picks)

    def extract_checked(self, picks):
        """After the versions are extracted: the modules' build IDs against the profile's (a derived profile otherwise), the version packed, the DLC and the control data"""
        o, g = self.o, self.g
        bad = [] if self.derived else [f'{v}: {x}' for v in self.versions for x in nsp.build_mismatch(self.dirs[v], v, g)]
        if bad and self.provisional: raise BuildError(f'not the builds the provisional profile registers: {"; ".join(bad)}')
        if bad:
            self.derived = f'not the builds game profile {g.id} registers: {"; ".join(bad)}'
            say(f'{self.derived}: packing {self.pkg_ver} from a profile derived from it')
            self.versions, self.dirs = [self.pkg_ver], {self.pkg_ver: self.dirs[self.pkg_ver]}
        self.game = self.dirs[self.pkg_ver]
        nsp.rmtree(self.work / 'profile-mem')   # an earlier run's --alias-headroom copy (mem_profile)
        if self.derived:   # the derived profile (android.tsv included) goes into the build folder, and every tool takes it first
            pdir = self.work / 'profile-derived'   # not profile/: an experimental port's copy there is the profile it derives from
            disp = nsp.derive_profile(g, pdir / g.id, self.pkg_ver, self.game, g.words('modules'))
            # automatic headroom only for another build: a registered one, derived because the folder lacks a shader version, keeps the layout it was tested with
            other = self.pkg_ver not in g.builds() or bool(nsp.build_mismatch(self.game, self.pkg_ver, g))
            gb = self.o.alias_headroom if self.o.alias_headroom is not None else (ALIAS_HEADROOM >> 30 if other else 0)
            if grown := alias_headroom(pdir / g.id / 'game.tsv', gb):
                self.derived_mem = f'its alias region has {gb} GB of headroom over the tested build\'s (mem_alias {grown[0]:#x} → {grown[1]:#x}); {ALIAS_HINT}'
                say(f'derived game profile: {self.derived_mem}' + ('' if self.o.alias_headroom is None else ' (--alias-headroom)'))
            self.use_profile_dir(pdir, first=True)
            self.g = game.load(g.id); self.ap = android_profile.AndroidProfile(self.g)
            say(f'derived game profile for {self.pkg_ver} ({disp}): {self.g.dir}')
            self.lost = [f'{x}: the port may fail where they are needed; register them for this build (dm/tools/nso_fnmap.py carries addresses over) or port a version the '
                         f'profile registers' for x in lost_patches(g.builds(), self.game / 'ExeFS', g.words('modules'))]
            for x in self.lost: say(f'[RED] {x}')
        else: self.mem_profile()
        self.aoc = self.pack_nup_dlc() if self.fam['dlc'] else None   # the container's DLC packages → aoc/<index>.img
        self.sysdata = self.copy_sysdata()
        self.base = next((self.dirs[v] for v in self.versions if picks[v][1] is None), self.dirs[self.versions[0]])
        self.app_name = o.app_name or nacp.name(self.base / 'control.nacp') or self.g.get('name', self.g.id)
        self.display = nacp.version(self.game / 'control.nacp') or nacp.version(self.base / 'control.nacp') or '1.0'
        lang_in = o.language or self.cfg.get('language')
        want = nsp.language_code(lang_in) if lang_in else 'en-US'
        if not want: raise BuildError(f'unknown game language {lang_in!r}')
        have = nacp.languages(self.game / 'control.nacp') or nacp.languages(self.base / 'control.nacp')
        self.lang = nsp.game_language(want, bool(lang_in), have)
        say(f'app: {self.app_name} {self.display} ({self.package}), game language {self.lang}')

    def mem_profile(self):
        """The player's --alias-headroom on a version the profile was brought up on (or a provisional or experimental profile): a copy of the profile in
        <build folder>/profile-mem/ with the bigger guest block, which every tool takes first. patches.py stays in dm/games, where patch_nso.py finds it. extract() removes
        an earlier run's copy before it, so the build folder keeps none without the option"""
        pdir = self.work / 'profile-mem'
        if not self.o.alias_headroom: return
        d = pdir / self.g.id; shutil.copytree(self.g.dir, d, ignore=shutil.ignore_patterns('patches.py', '__pycache__'))
        grown = alias_headroom(d / 'game.tsv', self.o.alias_headroom)
        if not grown:
            nsp.rmtree(pdir); say(f'--alias-headroom {self.o.alias_headroom}: {self.g.get("name", self.g.id)} declares no virtual address memory (sys_resource): its layout stays as it is'); return
        self.use_profile_dir(pdir, first=True)
        self.g = game.load(self.g.id); self.ap = android_profile.AndroidProfile(self.g)
        say(f'alias region: mem_alias {grown[0]:#x} → {grown[1]:#x} (+{self.o.alias_headroom} GB, --alias-headroom): {self.g.dir}')

    def pack_nup_dlc(self):
        """A NUP's DLC packages → <build folder>/aoc/<index>.img, one RomFS image per DLC (index = title ID − base − 0x1000), with
        scripts/pack_nup.py's packer: an image whose stamp says it was made from the container's tree is kept, one from another packer is checked against the container's
        hashes, and images of DLC no longer in the container go (pack_nup.pack_dlc, mirrored here for the per-DLC log lines). The images ship as they are: the host mounts
        DM_AOC_DIR/<index>.img like a folder (dm/host/hle_fs.c aoc_dir, hle_misc.c aoc_load lists them as owned)"""
        n, aoc = self.fam['nup'], self.work / 'aoc'
        want = {f'{tid - self.app - 0x1000}.img': k for tid, _, k in self.fam['dlc']}
        PROG.stage('pack DLC', step='packing')
        if aoc.is_dir():
            for f in aoc.iterdir():
                if f.name.removesuffix('.inputs.json') not in want: f.unlink(); say(f'DLC: removed {f.name} (not in {n.path.name})')
        how = {}
        try:
            for i, (name, k) in enumerate(sorted(want.items(), key=lambda kv: int(kv[0].split('.')[0]))):
                PROG.set(step=name, done=i, total=len(want), unit='DLC')
                how[name] = nsp.pack_nup.pack(n, k.romfs, aoc / name, say=lambda s: None, step=lambda s, name=name: PROG.set(step=f'{name}: {s}'))
                say(f'DLC index {name.removesuffix(".img")}: {k.name} → aoc/{name}, {(aoc / name).stat().st_size / 2**20:,.1f} MB'
                    + {'kept': ', reused (inputs unchanged)', 'verified': ', reused (image checked)'}.get(how[name], ''))
        except nsp.pack_nup.Error as e: raise BuildError(str(e)) from e
        kept = sum(1 for h in how.values() if h != 'packed')
        PROG.end(f'{len(want)} DLC' + (f', {kept} reused' if kept else ''))
        return aoc

    def copy_sysdata(self):
        """The profile's system data titles (android.tsv sysdata), each copied from the player's folder of them (--sysdata: <title ID, 16 hex digits>/ holding that title's
        files as plain files) into <work>/sysdata/<title ID>, which the data pack carries and the host mounts (DM_SYSDATA, dm/host/hle_fs.c). System content is never shipped
        with the tool and never decrypted by it: without the folder the host's stand-in is used (MiiModel: Mii heads that draw nothing), and the port says so.
        Returns the folder, or None"""
        ids = self.ap.sysdata
        out = self.work / 'sysdata'; nsp.rmtree(out)
        if not ids: return None
        need = ', '.join(f'{t:016x}' for t in ids)
        if not self.o.sysdata:
            say(f'[RED] {self.g.get("name", self.g.id)} reads system data titles ({need}); without --sysdata <a folder holding each as <title ID>/ with its files> '
                f'the host\'s stand-in is used and those parts draw nothing (MiiModel: the Mii heads)')
            return None
        PROG.stage('copy system data')
        have = {d.name.lower(): d for d in self.o.sysdata.iterdir() if d.is_dir()}
        if missing := [f'{t:016x}' for t in ids if f'{t:016x}' not in have]: raise BuildError(f'--sysdata: {self.o.sysdata} has no folder {", ".join(missing)}')
        for t in ids: shutil.copytree(have[f'{t:016x}'], out / f'{t:016x}')
        PROG.end(f'{need} from {self.o.sysdata}')
        return out

    def check_graphics(self):
        """What the Android host can run: NVN games whose shaders are all in their files. The other kinds need a step upstream runs on a Mac (booting the game in the Mac host)
        or a graphics layer the Android host does not have yet"""
        src = profile_guess.build_sources(self.game / 'ExeFS', self.game / 'RomFS', self.g.words('modules'))
        gfx = src['graphics'][0]
        # OpenGL ES: the device's own GL driver runs it (dm/android/gl_android.c); no shaders to translate, the game compiles its GLSL ES at run time
        self.gl = gfx == 'gl'
        if self.gl: say(f"{self.app_name} renders with OpenGL ({src['graphics'][1]}): the Android host hands its GL calls to the device's OpenGL ES driver"); return
        if gfx != 'nvn': raise BuildError(f'{self.app_name} renders with {gfx} ({src["graphics"][1]}): the Android host replays NVN or OpenGL ES only so far')
        # Game Freak's GFPAKs and Trinity packs with Oodle entries: decoded by the game's own decoder on the Android device (device_oodle); PKZ packs still need the Mac host
        self.oodle_why = src['oodle_packs'][1] if src['oodle_packs'][0] and ('GFPAK' in src['oodle_packs'][1] or 'Trinity' in src['oodle_packs'][1]) else ''
        # Unreal paks (version 11) and IoStore containers: their shader code archives are decoded with the game's own Oodle on the device too (device_ue)
        self.ue_why = src['ue_decode'][1] if src['ue_decode'][0] else ''
        why = self.oodle_why or self.ue_why
        if why:
            if not self.tools.get('adb'):   # adb is optional for a port that does not install (toolchain.require): this one needs it
                raise BuildError(f"{self.app_name}'s shaders are in Oodle-compressed archives ({why}): the port decodes them with the game's own decoder on the Android "
                                 f'device, so it needs adb and the device even without installing. {NO_ADB}; then connect the device (USB debugging on) and port again')
            try: Adb(self.tools['adb'], self.o.device or self.cfg.get('device'), log=say).pick()
            except (AdbError, KeyError) as e: raise BuildError(f"{self.app_name}'s shaders are in Oodle-compressed archives ({why}): the port decodes them with the game's own decoder on "
                                                               f'the Android device, so connect it (adb) and port again ({e})') from e
        for k in ('glslc_capture', 'ue_legacy') + (() if self.ue_why else ('ue_decode',)) + (() if self.oodle_why else ('oodle_packs',)):
            if src[k][0]: raise BuildError(f'{self.app_name} needs a step that boots the game in the Mac host ({src[k][1]}), which the Android port cannot run yet')

    # ---- the game's own Oodle decoder on the device, for the shader split (Pokémon Legends: Arceus's GFPAKs, Pokémon Legends: Z-A's Trinity packs) ----
    ODEV = '/data/local/tmp/nx2a-oodle'   # dmhost, the rewritten modules and the job, removed afterwards
    def device_oodle(self):
        """The Mac host's Oodle tool mode runs in the Android host as well (dm/host/hle_oodle.c DM_OODLE_JOB): the host built as an executable (build.py --exe) runs on the device
        with the rewritten modules and decodes with the game's own OodleLZ_Decompress, the same ARM64 code the Switch runs. Every Oodle entry of the GFPAKs and of the Trinity packs goes
        in one job file (1.6 GB for Pokémon Legends: Arceus, 4.4 GB for Pokémon Legends: Z-A's 223,018 files), pushed and decoded there in one run; only the entries that hold a BNSH
        shader come back (DM_OODLE_JOB_BNSH), written as the split's decoded folder (shader_split.py gfpak_decoded, trpfs_decoded). Streaming the entries through an adb forward
        instead reset the connection whenever both directions were busy.
        → the split's environment"""
        import mmap
        import struct
        PROG.set(step="the game's Oodle entries in a job file")
        tmp = self.work / 'tmp/oodle'; nsp.rmtree(tmp); tmp.mkdir(parents=True)
        recs, job = [], tmp / 'job.bin'   # recs: (label, archive size, entry index) of each record, in order; a Trinity file's index is (pack offset, index in the pack)
        with open(job, 'wb') as jf:
            jf.write(b'DMOJ' + struct.pack('<I', 0))
            for v in self.versions:
                rom = self.dirs[v] / 'RomFS'
                for p in sorted(rom.rglob('*.gfpak')):
                    d = p.read_bytes()
                    if d[:8] != b'GFLXPACK': continue
                    n, _, fo = struct.unpack_from('<IIQ', d, 0x10); label = '/' + p.relative_to(rom).as_posix()
                    for i in range(n):
                        ct, usz, csz, off = struct.unpack_from('<2xHII4xQ', d, fo + 0x18 * i)
                        if ct == 3: jf.write(struct.pack('<II', csz, usz) + d[off:off + csz]); recs.append((label, len(d), i))
                for p in sorted(rom.rglob('*.trpfs')):
                    if (packs := trinity.packs(str(p))) is None: continue
                    label = '/' + p.relative_to(rom).as_posix()
                    with open(p, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
                        for off, _, _ in packs:
                            for k, _, comp, n, st, sz in trinity.pack_files(d, off):
                                if comp == 3: jf.write(struct.pack('<II', sz, n)); jf.write(d[st:st + sz]); recs.append((label, len(d), (off, k)))
            jf.seek(4); jf.write(struct.pack('<I', len(recs)))
        PROG.set(step=f"the game's Oodle decoder on the device: {len(recs):,} entries, {job.stat().st_size / 2**30:.1f} GB")
        self.device_oodle_job(job, tmp / 'job.out', bnsh=True)
        # Index result ranges, not their payloads: read_bytes + entry slices + joins held several copies of the decoded shaders in RAM.
        # Check every record before writing a decoded archive; a short last payload used to be silently accepted by a bytes slice.
        by = {}   # label → (archive size, {index: (offset in job.out, length)})
        with (tmp / 'job.out').open('rb') as result:
            total = os.fstat(result.fileno()).st_size; head = result.read(8)
            if len(head) != 8 or head[:4] != b'DMOR' or struct.unpack_from('<I', head, 4)[0] != len(recs):
                raise BuildError("the game's Oodle decoder on the device answered for other entries than it was given")
            for label, size, i in recs:
                word = result.read(4)
                if len(word) != 4: raise BuildError(f"the game's Oodle decoder on the device returned a truncated result for {label} entry {i}")
                n = struct.unpack('<I', word)[0]
                ent = by.setdefault(label, (size, {}))[1]
                if n == 0xffffffff: continue
                if n == 0: raise BuildError(f"the game's Oodle decoder on the device failed on {label} entry {i}")
                off = result.tell()
                if n > total - off: raise BuildError(f"the game's Oodle decoder on the device returned a truncated result for {label} entry {i}")
                ent[i] = (off, n); result.seek(n, os.SEEK_CUR)
            dec = tmp / 'decoded'; dec.mkdir()
            for label, (size, ent) in by.items():
                trpfs = label.endswith('.trpfs')
                with (dec / (label.lstrip('/').replace('/', '__') + '.dec')).open('wb') as out:
                    out.write((b'DTPD' if trpfs else b'DGFD') + struct.pack('<QI', size, len(ent)))
                    for i, (off, n) in sorted(ent.items()):
                        out.write(struct.pack('<QII', *i, n) if trpfs else struct.pack('<II', i, n))
                        result.seek(off)
                        while n:
                            chunk = result.read(min(n, 1 << 20))
                            if not chunk: raise BuildError(f"the game's Oodle decoder on the device returned a truncated result for {label} entry {i}")
                            out.write(chunk); n -= len(chunk)
        nsp.rmtree(tmp / 'job.out')
        say(f"shaders in Oodle-compressed archives ({self.oodle_why}): {len(recs):,} entries decoded by the game's own decoder on the device, "
            f"{sum(len(e) for _, e in by.values()):,} of them hold shaders")
        return {'DM_GFPAK_DECODED': str(dec)}
    def device_oodle_job(self, job, out, bnsh=False):
        """One Oodle job file (hle_oodle.c: "DMOJ" records) decoded on the device into out ("DMOR"); the job file is removed. The host as an executable and the rewritten modules
        go to the device once a port (device_oodle_end removes them). bnsh: only the entries that hold a BNSH shader come back (DM_OODLE_JOB_BNSH)"""
        adb = getattr(self, 'oodle_adb', None)
        if not adb:
            adb = Adb(self.tools['adb'], self.o.device or self.cfg.get('device'), log=say); adb.pick(); adb.keep_awake()
            host = self.aw / ('host-debug' if self.o.debug else 'host')   # the host stage's own folder: its objects serve both
            PROG.set(step="building the host as a tool for the game's Oodle decoder")
            nsp.run([PY, DM / 'android/build.py', '--game', self.g.id, '--ndk', self.tools['ndk'], '--out', host, '--exe', '--jobs', str(self.o.jobs)] + ([] if self.o.debug else ['--release']),
                    self.logs / 'android_oodle_host.log', env=self.env)
            adb.shell(f'rm -rf {self.ODEV}; mkdir -p {self.ODEV}/mods', check=False)
            adb.push_file(host / 'dmhost', f'{self.ODEV}/dmhost'); adb.push_tree(self.patched, f'{self.ODEV}/mods')
            self.oodle_adb = adb
        adb.push_file(job, f'{self.ODEV}/job.bin'); nsp.rmtree(job)
        # (the device's timeout ends the decoder before adb gives up, so no decoder is left running and holding memory on the device)
        r = adb.shell(f'chmod 755 {self.ODEV}/dmhost; cd {self.ODEV} && rm -f job.bin.out && DM_OODLE_JOB={self.ODEV}/job.bin{" DM_OODLE_JOB_BNSH=1" if bnsh else ""} timeout 3300 ./dmhost mods '
                      f'> job.log 2>&1; echo "exit $?"; grep -a -e DM_OODLE_JOB -e RED job.log | tail -5', timeout=3600)
        (self.logs / 'android_oodle_job.log').write_text(r, encoding='utf-8')
        if 'exit 0' not in r: raise BuildError(f"the game's Oodle decoder on the device failed (see {self.logs / 'android_oodle_job.log'})")
        adb.run('pull', f'{self.ODEV}/job.bin.out', str(out), timeout=1800)
        adb.shell(f'rm -f {self.ODEV}/job.bin {self.ODEV}/job.bin.out', check=False)

    # ---- Unreal Engine shader code archives decoded with the game's own Oodle on the device (the Mac does it in decode_ue_shaders) ----
    UE_ROUNDS = 4
    def device_ue(self):
        """Unreal Engine keeps its shaders in shader code archives that only the game's own Oodle decodes: in its paks (version 11; each shader Oodle-compressed, Octopath Traveler 0), or
        in IoStore containers (Unreal Engine 5.6, FINAL FANTASY RESONANCE: shader libraries whose shader groups are Oodle-compressed as wholes, 5,919 groups in 64 KB container blocks
        that are stored). uepak.job reads both through a decoder it calls one stream at a time; on the Mac that is the host over a pipe (OodleHost), which adb cannot carry (its stdin is
        not binary-safe on Windows, and a forward reset when both directions were busy). Here it runs in rounds instead: uepak.job runs with a decoder that answers from the
        streams decoded so far and notes the others (answering zeros, so a stream that depends on one noted is noted only in a later round, with its real bytes, and a read that
        fails on the zeros ends the round); the noted ones go to the device as one job (device_oodle_job), and the next round runs. A round that notes nothing has decoded everything;
        its per-shader Oodle job (paks) goes to the device as well, and the decoded archives land in <version dir>/ue_shaders, where the split reads them, with the NSP script's stamp"""
        import hashlib
        import struct
        todo = {v: self.dirs[v] for v in self.versions if not ((self.dirs[v] / 'ue_shaders/stamp').exists() and (self.dirs[v] / 'ue_shaders/stamp').read_text() == nsp.ue_stamp(self.dirs[v]))}
        if not todo: return
        PROG.add(1); PROG.stage('UE shader decode', step='the shader code archives')
        tmp = self.work / 'tmp/ue'; total = 0
        for v, d in todo.items():
            cache, jd = {}, tmp / f'job_{v}'
            for rnd in range(self.UE_ROUNDS):
                want = {}
                def dec(comp, n):
                    k = (hashlib.sha1(comp).digest(), n)
                    if k in cache: return cache[k]
                    want.setdefault(k, bytes(comp)); return bytes(n)
                nsp.rmtree(jd); PROG.set(step=f'{v}: the shader code archives (round {rnd + 1})')
                try: listing, n = uepak.job(str(d / 'RomFS'), str(d / 'ExeFS/main'), str(jd), decode=dec)
                except (ValueError, struct.error, IndexError) as e:
                    if not want: raise BuildError(f'{v}: the Unreal shader code archives do not read: {e}') from e
                if not want: break
                job, out = tmp / 'round.job', tmp / 'round.out'
                with open(job, 'wb') as f:
                    f.write(b'DMOJ' + struct.pack('<I', len(want)))
                    for (_, raw), comp in want.items(): f.write(struct.pack('<II', len(comp), raw) + comp)
                PROG.set(step=f"{v}: {len(want):,} Oodle streams with the game's decoder on the device (round {rnd + 1})")
                self.device_oodle_job(job, out)
                b = out.read_bytes(); nsp.rmtree(out)
                if b[:4] != b'DMOR' or struct.unpack_from('<I', b, 4)[0] != len(want): raise BuildError("the game's Oodle decoder on the device answered for other streams than it was given")
                o, got = 8, 0
                for k in want:
                    ln = struct.unpack_from('<I', b, o)[0]; o += 4
                    if ln == k[1]: cache[k] = b[o:o + ln]; got += 1   # a stream decoded from zeros fails (0) and is asked for again with its real bytes
                    o += ln if ln != 0xffffffff else 0
                say(f'{v}: round {rnd + 1}: {got:,} of {len(want):,} Oodle streams decoded on the device')
                if not got: raise BuildError(f"{v}: the game's Oodle decoder on the device decoded none of {len(want):,} streams (see {self.logs / 'android_oodle_job.log'})")
            else: raise BuildError(f'{v}: the Unreal shader code archives still need Oodle streams after {self.UE_ROUNDS} rounds')
            if not listing: raise BuildError(f'the RomFS has Unreal paks, but none under {d / "RomFS"} holds a shader code archive: where the shaders are has to be found first')
            if n:   # Oodle-compressed shaders in the paks' archives (Octopath Traveler 0): uepak.job's own job file
                PROG.set(step=f"{v}: {n:,} shaders with the game's decoder on the device")
                self.device_oodle_job(jd / 'oodle.job', jd / 'oodle.job.out')   # (finish reads job.json and the output only)
            out = d / 'ue_shaders.partial'; nsp.rmtree(out)
            uepak.finish(str(jd), str(out)); (out / 'stamp').write_text(nsp.ue_stamp(d))
            nsp.swap_in(out, d / 'ue_shaders'); nsp.rmtree(jd)
            say(f'{v}: ' + '; '.join(f'{x["name"]} {x["shaders"]:,} shaders' + (f' ({x["compression"]})' if x.get('compression') else '') for x in listing))
            total += n + sum(x['shaders'] for x in listing if x['compression'] == 'IoStore, decoded')
        nsp.rmtree(tmp)
        PROG.end(f'{total:,} shaders decoded on the device')
    def device_oodle_end(self):
        adb = getattr(self, 'oodle_adb', None)
        if not adb: return
        self.oodle_adb = None
        try: adb.shell(f'rm -rf {self.ODEV}', check=False); adb.release_awake()
        except AdbError as e: say(f'the Oodle decoder left on the device ({e}): {self.ODEV}')

    # ---- 60 fps (--fps60): the profile's own cap (fps_target: frame-step stubs or hle_fpslock.c's rows), else the community's FPSLocker config of the build ----
    def fps_unlock(self):
        self.fps_env, self.fps_files = [], {}
        self.env.pop('DM_PATCHES_EXTRA', None)
        if not self.o.fps60: return
        PROG.stage('60 fps', step='the game profile')
        if self.g.get('fps_target', '0') != '0':
            self.fps_env = ['DM_FPS_TARGET=60']; PROG.end('the game profile\'s own frame-rate cap (fps_target), at 60'); return
        img, bid = fpslocker.nso_image(self.game / 'ExeFS/main')
        src = fpslocker.url(self.g.id, bid); d = self.aw / 'fpslock'; d.mkdir(exist_ok=True); cache = d / f'{bid[:16].upper()}.yaml'
        PROG.set(step='fetching the FPSLocker-Warehouse config')
        try: text = fpslocker.fetch(self.g.id, bid)
        except OSError as e:
            if not cache.is_file(): say(f'[RED] 60 fps: {src} could not be fetched ({e}): no FPSLocker config applied; built-in profile patches are unaffected'); PROG.end('external config not fetched; built-in patches unaffected'); return
            text = cache.read_text(encoding='utf-8'); say(f'[RED] 60 fps: {src} could not be fetched ({e}): using the copy fetched before')
        if text is None:
            nsp.rmtree(cache); say(f'60 fps: FPSLocker-Warehouse has no config for main build {bid[:16].upper()}: no FPSLocker config applied; built-in profile patches are unaffected'); PROG.end('no external config for this build; built-in patches unaffected'); return
        cache.write_text(text, encoding='utf-8')
        try: tsv, cuts = fpslocker.convert(text, img, bid, src)
        except fpslocker.Refused as e: say(f'[RED] 60 fps: {src} cannot be applied ({e}): no FPSLocker config applied; built-in profile patches are unaffected'); PROG.end('external config not applicable; built-in patches unaffected'); return
        (d / 'fpslock.tsv').write_text(tsv, encoding='utf-8', newline='\n')
        if cuts:   # code bytes: the rewriter's cuts, applied before it rewrites main (patch_nso.py DM_PATCHES_EXTRA; part of the rewrite's reuse key)
            (d / 'patches.py').write_text(fpslocker.patches_py(bid, cuts, src), encoding='utf-8', newline='\n'); self.env['DM_PATCHES_EXTRA'] = str(d / 'patches.py')
        # FPSLocker paces the presents for its target itself, whatever interval the game asks for, so its configs leave the game's interval alone: presents follow the display (present_interval display)
        self.fps_env = ['DM_FPS_TARGET=60', f'DM_FPS_LOCKS={datapack.files_folder(self.package)}/fpslock.tsv', 'DM_PRESENT_INTERVAL=display']
        self.fps_files = {'fpslock.tsv': d / 'fpslock.tsv'}
        n = tsv.count('\n') - 3
        say(f'60 fps: FPSLocker-Warehouse config {src}, by masagrator and contributors: {n} memory write(s)' + (f', {len(cuts)} code cut(s)' if cuts else ''))
        PROG.end(f'{n} memory write(s)' + (f', {len(cuts)} code cut(s)' if cuts else ''))

    # ---- rewrite: patch_nso.py for the Android host's thread slots ----
    def rewrite(self):
        self.patched = self.aw / f'patched_{self.pkg_ver}'   # beside, not over, an iOS build's patched_<version>: the rewrite's reuse key does not include the target
        nsp.rewrite(PY, NXNATIVE, self.game / 'ExeFS', self.patched, dict(self.env, DM_TARGET='android'), self.logs, self.g)
        if self.derived or self.provisional:   # the keys that need the rewritten modules (upstream's provisional steps)
            nsp.provisional_prep(PY, NXNATIVE, self.env, self.logs, self.g)
            self.g = nsp.refine_after_rewrite(self.g, self.game, self.patched)
            if self.provisional and profile_guess.heap_check_needed(self.game / 'ExeFS') and not nsp.heap_checked(self.g):
                say('[RED] no heap check: it boots the game in the Mac host; the provisional profile keeps its guessed heap keys')

    def derive_shader_tables(self):
        """Upstream's derive_dlc hook for split_shaders: the split's tables differ from the registered ones only in DLC shaders (/aoc/<index>/ sources; dlc_only_shader_change
        checked it), as when the player's DLC is not the set the profile's tables were split with (Donkey Kong Bananza's NUP holds its DLC, the profile was split without it). The
        registered game.tsv, its patches and android.tsv are kept and only the shader tables are made again, in <build folder>/profile-shaders/<id>/, which every later tool takes
        first (the Vulkan shader build keys on the profile's files). Returns the derived profile"""
        g = self.g; pdir = self.work / 'profile-shaders'
        nsp.derive_profile(g, pdir / g.id, self.pkg_ver, self.game, g.words('modules'), self.app, shader_only=True)
        self.use_profile_dir(pdir, first=True)
        self.g = game.load(g.id); self.ap = android_profile.AndroidProfile(self.g)
        self.derived_shaders = f'the DLC\'s shaders or newly read compute kernels are not in game profile {g.id}\'s tables'
        say(f'{self.derived_shaders}: using a shader-only derived profile at {self.g.dir}; registered module fixes are preserved')
        return self.g

    # ---- shaders: upstream's split, then SPIR-V for the Vulkan backend ----
    def shaders(self):
        if getattr(self, 'gl', False):   # an OpenGL ES game: the driver compiles its shaders on the device
            self.dmsv = None
            for st in ('shader split', 'Vulkan shaders'): PROG.stage(st); PROG.end('none: the game renders with OpenGL ES')
            return
        sv = self.versions
        pkg = self.work / 'shader' / 'pkg'
        try:
            if getattr(self, "ue_why", ""): self.device_ue()   # Unreal's shader code archives, decoded on the device into <version dir>/ue_shaders before the split reads them
            own = bool(self.derived or self.provisional)
            nsp.split_shaders(PY, NXNATIVE, [self.dirs[v] / 'RomFS' for v in sv], [self.dirs[v] / 'ExeFS/main' for v in sv], pkg, self.env, self.logs, self.g, own,
                               oodle=self.device_oodle if self.oodle_why else None,   # Oodle-compressed archives: the game's own decoder on the device
                               dlc_roms=sorted(p for p in self.aoc.iterdir() if p.is_dir() or p.suffix == '.img') if self.aoc else (),   # the DLC roots, aoc/<index>.img images (or legacy folders): DLC with shaders of its own (Xenoblade Chronicles 3's archives)
                               derive_dlc=None if own else self.derive_shader_tables,   # the player's DLC is not the set the profile's tables were split with: a shader-only derived profile (upstream's derive_dlc)
                               derive_compute=None if own else self.derive_shader_tables)   # compute kernels a newer reader finds that the tables lack (split_shaders' strict additive-compute check; droidplay-core 5d1ebdd2d: AI: THE SOMNIUM FILES 1.0.1)
        finally: self.device_oodle_end()
        self.dmsv = self.aw / 'shaders.dmsv'; kf = self.aw / 'shaders.dmsv.key'; cap = self.aw / 'captured_shaders'
        PROG.stage('Vulkan shaders', step='building the translator')
        xlate, xkey = self.translator()
        PROG.set(step='checking the inputs')
        def input_key():
            return nsp.fingerprint(nsp.package_key(pkg), ('files', [DM / 'android/tools' / name for name in ('shader_vk.py', 'dmsv.py', 'shader_products.py', 'shader_meshwrap.py', 'shader_pvgs.py', 'shader_padwave.py')] + nsp.tool_files(NXNATIVE)),
                                   ('files', nsp.profile_files(self.g)), xkey, product_cache.inventory(Path(xlate).parent),
                                   ('files', sorted(cap.glob('*.bin'))), self.o.vulkan_depth_remap)
        key = input_key()
        published_report = Path(str(self.dmsv) + '.report.json')
        if (note := product_cache.reused(kf, key, self.dmsv, companions=(published_report,))) is not None:
            PROG.end(f'{note}, reused (inputs unchanged)'); return
        tmp = self.dmsv.with_name('shaders.dmsv.partial'); nsp.rmtree(tmp)
        report = Path(str(tmp) + '.report.json'); nsp.rmtree(report)
        def line(s):
            if m := re.match(r'(translating|compressing) (\d+) shaders', s): PROG.set(step=f'{m.group(1)} {int(m.group(2)):,} shaders')   # compressing: the bundle's SPIR-V (dmsv.py)
            elif s.startswith('[RED] '): say(s)
        depth_args = ['--depth-remap'] if self.o.vulkan_depth_remap else []
        nsp.run([PY, DM / 'android/tools/shader_vk.py', pkg, tmp, '--jobs', str(self.o.jobs), '--dotnet', self.tools['dotnet'], '--xlate', xlate, '--capture', cap, '--report', report] + depth_args,
                self.logs / 'android_shaders.log', env=self.env, on_line=line)
        import shader_products
        try:
            count, expected, complete = shader_products.check_bundle(tmp, json.loads(report.read_text(encoding='utf-8')))
            if input_key() != key: raise ValueError('shader inputs changed during export; port again')
        except (OSError, ValueError, TypeError, KeyError) as e:
            raise BuildError(f'invalid shader export: {e} (see {self.logs / "android_shaders.log"})') from e
        if count == 0: raise BuildError(f'no shader translated (see {self.logs / "android_shaders.log"})')
        note = f'{count:,} of {expected:,} shaders, {tmp.stat().st_size / 2**20:,.0f} MB'
        # Unsupported shaders are deterministic for these inputs; retain their report on reuse.
        if not complete:
            note += f', {expected - count:,} failed (see shaders.dmsv.report.json)'
            say('[RED] ' + note)
        nsp.swap_in(tmp, self.dmsv)
        report.replace(published_report)
        product_cache.stamp(kf, key, self.dmsv, note, complete=complete, companions=(published_report,))
        PROG.end(note)
        for d in (self.work / 'tmp').glob('shvk_*'): nsp.rmtree(d)   # the translator's work folders

    def pull_captures(self):
        """Shaders whose code no game file holds: the app saves each one the bundle lacks on the device (gfx_vk_shader.c vk_shader_missing), and they are
        pulled here into <build folder>/android/captured_shaders, kept from port to port, for shader_vk.py to translate into the bundle (Xenoblade Chronicles 3: effect and model shaders).
        Only for an install, which has the device; a device that cannot be reached leaves the captures already pulled"""
        adb = Adb(self.tools['adb'], self.o.device or self.cfg.get('device'), log=say)
        try:
            adb.pick()
            got = adb.pull_new(f'{datapack.files_folder(self.package)}/captured_shaders', self.aw / 'captured_shaders', pattern=lambda n: re.fullmatch(r'[0-9a-f]{16}\.bin', n))
        except AdbError as e: say(f'shaders captured on the device not pulled ({e})'); return
        if got: say(f'{len(got)} shader(s) missing from the bundle, captured on the device: {" ".join(n[:16] for n in got)}')

    def translator(self):
        """The shader translator (dm/gfx/tools/dmsh_xlate over dm/third_party/ryujinx) built from the repository's source with the player's .NET SDK, once for every game,
        in <user dir>/tools/dmsh_xlate: (dmsh_xlate.dll, the source's key). Not the iOS chain's prebuilt dm/gfx/tools/dmsh_xlate_bin, which only a Mac can rebuild
        (its lock fingerprints Apple's Metal compiler): Android takes a translator fix as soon as it is in the source"""
        src = DM / 'gfx/tools/dmsh_xlate'; ryu = DM / 'third_party/ryujinx'
        def source_key():
            files = sorted([p for root in (src, ryu) for p in root.rglob('*') if p.is_file() and
                            (p.suffix in ('.cs', '.csproj', '.props', '.targets') or p.name in ('global.json', 'NuGet.Config', 'nuget.config'))
                            and not {'bin', 'obj'} & set(p.relative_to(root).parts)])
            return nsp.fingerprint([str(p.relative_to(DM)) for p in files], ('files', files),
                                   ('cmd', [str(self.tools['dotnet']), '--version']), env=self.env)
        key = source_key()
        out = paths.user_dir() / 'tools/dmsh_xlate'; kf = out.with_name('dmsh_xlate.key'); dll = out / 'dmsh_xlate.dll'
        if dll.is_file() and product_cache.reused(kf, key, out) is not None:
            return dll, nsp.fingerprint(key, product_cache.inventory(out))
        tmp = out.with_name('dmsh_xlate.partial'); nsp.rmtree(tmp)
        nsp.run([self.tools['dotnet'], 'build', src, '-c', 'Release', '-o', tmp, '-nologo', '-v', 'quiet'], self.logs / 'android_translator_build.log', env=self.env)
        if not (tmp / 'dmsh_xlate.dll').is_file(): raise BuildError(f'the translator built without dmsh_xlate.dll (see {self.logs / "android_translator_build.log"})')
        if source_key() != key: raise BuildError('translator inputs changed during build; port again')
        nsp.swap_in(tmp, out); product_cache.stamp(kf, key, out)
        return dll, nsp.fingerprint(key, product_cache.inventory(out))

    # ---- host: the Android host built for this profile with the player's NDK ----
    def host(self):
        PROG.stage('host', step=f'NDK {self.tools["ndk"].name}')
        out = self.aw / ('host-debug' if self.o.debug else 'host')
        nsp.run([PY, DM / 'android/build.py', '--game', self.g.id, '--ndk', self.tools['ndk'], '--out', out, '--lib', '--jobs', str(self.o.jobs)] + ([] if self.o.debug else ['--release'])
                + (['--adrenotools'] if self.o.vulkan_driver else []), self.logs / 'android_host.log', env=self.env)
        self.so = out / 'libdmhost.so'
        if not self.so.is_file(): raise BuildError(f'build.py made no {self.so}')
        ph = out / 'gen' / self.g.id / 'game_profile.h'   # the profile the host was built from, for the data pack (porter host compares it with its checkout's)
        self.profile_h = hashlib.sha256(ph.read_bytes()).hexdigest() if ph.is_file() else None
        PROG.end(f'{self.so.stat().st_size / 2**20:.1f} MB')

    # ---- apk: the host as a NativeActivity app, signed with the player's key ----
    def apk(self):
        PROG.stage('APK')
        stem = app_stem(self.g, self.app_name)
        self.apk_path = self.o.out / f'{stem}.apk'; self.o.out.mkdir(parents=True, exist_ok=True)
        icon = self.icon()
        code = version_code(self.pkg_ver, self.o.vercode_offset)
        if self.o.vercode_offset: say(f'versionCode {code} ({self.pkg_ver} + 1 + offset {self.o.vercode_offset})')
        external = self.external_activity() if self.o.external_display or self.o.native_keyboard else self.keep_alive_only()
        driver = self.o.vulkan_driver
        if driver and driver.name != driver_lib_name(driver):   # packed under a lib*.so name (driver_lib_name), copied beside the host library
            driver = self.so.parent / driver_lib_name(driver); shutil.copyfile(self.o.vulkan_driver, driver)
            say(f'--vulkan-driver: {self.o.vulkan_driver.name} is packed as {driver.name} (Android extracts only lib*.so libraries)')
        nsp.run([PY, DM / 'android/apk/mkapk.py', self.so, self.apk_path, paths.signing_key(), '--package', self.package, '--label', self.app_name, '--lib', 'dmhost',
                 '--version-code', str(code), '--version-name', self.display]
                + (['--landscape'] if self.ap.landscape else []) + icon + self.theme() + self.ui_font() + external + ([] if self.o.debug else ['--release'])
                + [a for f in ([driver] + [self.so.parent / n for n in ADRENOTOOLS_LIBS] if driver else []) for a in ('--extra-so', str(f))],
                self.logs / 'android_apk.log', env=self.env)
        self.result['apk'] = str(self.apk_path)
        PROG.end(f'{self.apk_path.name}, {self.apk_path.stat().st_size / 2**20:.1f} MB')

    def keep_alive_only(self):
        """A code-less APK gets the keep-alive service (java/org/nx2a/KeepAlive.java: a game left with HOME stays in memory) when javac and an Android SDK are there;
        without them the APK stays code-less, as before, and Android may end the game in the background"""
        try: return self.external_activity()[:2] + ['--keep-alive']
        except BuildError:
            say('no javac or Android SDK (ANDROID_HOME): the APK has no keep-alive service, and Android may end the game while it is in the background'); return []

    def external_activity(self):
        javac = shutil.which('javac')
        roots = toolchain._sdk_roots()
        platforms = [p for root in roots for p in (root / 'platforms').glob('android-*/android.jar')]
        d8s = [p for root in roots for p in (root / 'build-tools').glob('*/d8' + ('.bat' if os.name == 'nt' else ''))]
        def version(p): return tuple(int(x) for x in re.findall(r'\d+', p.parent.name))
        if not javac or not platforms or not d8s:
            raise BuildError('--external-display / --native-keyboard needs javac and an Android SDK with a platform and build-tools (set ANDROID_HOME)')
        platform, d8 = max(platforms, key=version), max(d8s, key=version)
        out = self.aw / 'external-activity'; classes, dex = out / 'classes', out / 'dex'
        shutil.rmtree(out, ignore_errors=True); classes.mkdir(parents=True); dex.mkdir()
        sources = sorted((DM / 'android/java/org/nx2a').glob('*.java'))
        nsp.run([javac, '-source', '8', '-target', '8', '-classpath', platform, '-d', classes, *sources], self.logs / 'android_external_java.log', env=self.env)
        nsp.run([d8, '--min-api', '29', '--lib', platform, '--output', dex, *sorted(classes.rglob('*.class'))], self.logs / 'android_external_dex.log', env=self.env)
        activity = 'KeyboardExternalActivity' if self.o.native_keyboard else 'ExternalActivity'
        if not (self.o.external_display or self.o.native_keyboard): return ['--dex', dex / 'classes.dex']
        return ['--dex', dex / 'classes.dex', '--keep-alive', '--activity', 'org.nx2a.' + activity if self.o.external_display else 'org.nx2a.GameActivity']

    def theme(self):
        """The on-screen gamepad's theme: only the game's own pack goes in the APK (dm/android/themes/themes.tsv maps title IDs to packs; a game with no row
        gets the ergo pack), as assets/overlay/ (theme.tsv and an atlas per layout), which the app reads at its first frame (dm/android/overlay_theme.c)"""
        pack = android_profile.theme(self.g.id)
        files = [pack / 'theme.tsv'] + [pack / f'{lay}.png' for lay in android_profile.LAYOUTS]
        missing = [f.name for f in files if not f.is_file()]
        if missing: say(f'[RED] the gamepad theme {pack.name} has no {", ".join(missing)}: the app draws its gamepad without a theme'); return []
        self.result['theme'] = pack.name; say(f'gamepad theme: {pack.name}')
        return [a for f in files for a in ('--asset', f'overlay/{f.name}={f}')]

    def ui_font(self):
        """The overlay's font (dm/android/overlay_theme.c dm_overlay_font) and, as its license asks, the license files beside it, as assets/font/"""
        return [a for n, f in ui_font_assets().items() for a in ('--asset', f'{n}={f}')]

    def icon(self):
        """mkapk's icon arguments: the game's icon (the control data's English one, saved as icon.jpg) as a 256 px PNG, and an adaptive icon's layers
        (Android 8+ launchers draw a plain icon small on a white disc): the icon fills the 72 dp the launcher's mask shows, over a blurred copy that fills
        the 108 dp layer. [] without Pillow or an icon"""
        src = next((d / 'icon.jpg' for d in (self.game, self.base) if (d / 'icon.jpg').exists()), None)
        if getattr(self.o, 'icon', ''): src = Path(self.o.icon).expanduser()   # --icon: the player's own image wins
        elif not src:   # no control data (a NUP or a dump folder packed without it): an image beside the package or in the icon folder, by the game's name
            names = [self.nup.stem] if self.nup else []; names += [self.app_name, self.g.get('name', ''), 'icon']
            dirs = [self.o.folder] + ([Path(self.cfg['icons']).expanduser()] if self.cfg.get('icons') else [])
            src = next((d / f'{n}{ext}' for d in dirs for n in names if n for ext in ('.png', '.jpg', '.jpeg') if (d / f'{n}{ext}').is_file()), None)
            if src: say(f'app icon: {src}')
        if not src: say('[RED] no game icon in the extraction, none beside the package, none in the icon folder (porter config icons <folder>): the app gets the system\'s default icon'); return []
        if not src.is_file(): raise BuildError(f'--icon: no such image: {src}')
        try: from PIL import Image, ImageFilter
        except ImportError: say('[RED] no Pillow (pip install pillow): the app gets the system\'s default icon'); return []
        art = Image.open(src).convert('RGB'); plain, fg, bg = self.aw / 'icon.png', self.aw / 'icon_fg.png', self.aw / 'icon_bg.png'
        art.resize((256, 256), Image.LANCZOS).save(plain)
        # 108 dp layer, the art at 72 dp (what a round launcher mask shows) or the profile's android_icon_dp (64 for art whose title runs to its edges, so a
        # round mask keeps it whole), over a lightly blurred copy (24 px of blur read as a smeared halo in square masks)
        layer, shown = 432, round(4 * float(self.g.get('android_icon_dp', 72)))
        art.resize((layer, layer), Image.LANCZOS).filter(ImageFilter.GaussianBlur(10)).save(bg)
        top = Image.new('RGBA', (layer, layer)); top.paste(art.resize((shown, shown), Image.LANCZOS), ((layer - shown) // 2,) * 2); top.save(fg)
        return ['--icon', plain, '--icon-fg', fg, '--icon-bg', bg]

    # ---- data: the files the app reads from its files folder ----
    def pack_profile_files(self):   # the profile files the pack is made from: upstream.py takes android.tsv out of profile_files (no shader stage reads it), and the
        return [p for p in nsp.profile_files(self.g) if p != self.ap.path] + [self.ap.path]   # pack's env.txt and settings come from its rows (Kirby's pack kept two removed rows)

    def data(self):
        PROG.stage('data pack', step='button-icon font')
        font_env, font_files = self.button_font()
        if self.o.shared_font:   # the host serves it for every shared-font type but the button icons (hle_sdk16.c font_get)
            font_env, font_files = font_env + [f'DM_SHARED_FONT={datapack.files_folder(self.package)}/standard.ttf'], {**font_files, 'standard.ttf': self.o.shared_font}
        dst = self.o.out / f'{app_stem(self.g, self.app_name)}-data'
        env = self.fps_env + font_env + (['DM_VK_MT_REPLAY=1'] if self.o.mt_replay else []) + ([f'DM_VK_DRIVER={driver_lib_name(self.o.vulkan_driver)}'] if self.o.vulkan_driver else [])
        if self.dmsv and self.o.vulkan_depth_remap:
            env.append('DM_VK_SHADER_DEPTH_REMAP=1')
        files = {**self.fps_files, **font_files}
        # The starter pipeline list (gfx_vk_exec.c prewarm_start): a vk_pipelines.bin recorded in play, kept in the game's profile as vk_pipelines.seed.bin. On the
        # device its entries the player's own list lacks are added to it, so a new install (or an emptied list) prewarms the effects earlier play met
        seed = self.ap.path.parent / 'vk_pipelines.seed.bin'
        if seed.is_file(): files['vk_pipelines.seed.bin'] = seed
        # The profile's shader pair lists (gfx_vk_exec.c warm_setup): the warm-up makes the parts of the shaders they name (with the programs met in play) first, behind
        # the loading screen, and the rest of the bundle last, in the background (the idea is Peanuts Native ef89eed's)
        for n in ("shader_pairs.tsv", "pso_pairs.tsv", "pso_manifest.tsv"):   # (pso_manifest.tsv: its C rows feed the compute fill, gfx_vk_exec.c compute_fill_main)
            if (self.ap.path.parent / n).is_file(): files[n] = self.ap.path.parent / n
        # Reuse: the pack is 186,000 hard links for a Switch 2 game (Ocarina of Time: 2:45 on an idle disk, 11 min beside another reader), made again on every run though an
        # app-only rebuild changes none of it. Its inputs are the stages' own keys (the rewrite's and the shader bundle's key files, the RomFS image's stamp), the profile, the
        # DLC / system data trees and the rows written into it; with the same key and the pack's manifest in place, the pack stands
        kf = dst.with_name(dst.name + '.key')
        stamps = [Path(str(self.patched) + '.key'), self.dmsv.with_name(self.dmsv.name + '.key'), self.game / 'RomFS.img.inputs.json', Path(__file__).with_name('datapack.py')]
        key = nsp.fingerprint(('files', stamps + sorted(files.values())), ('files', self.pack_profile_files()), ('tree', self.aoc) if self.aoc else 'no aoc', ('tree', self.sysdata) if self.sysdata else 'no sysdata',
                              (self.pkg_ver, self.display, self.lang, self.package, list(env), TOUCH_SETTINGS if self.o.touch else None, sorted(files)))
        if (dst / datapack.MANIFEST).is_file() and nsp.reused(kf, key) is not None:
            man = datapack.read_manifest(dst); self.data_path = dst; self.result['data'] = str(dst)
            PROG.end(f'{man["files"]:,} files, {man["bytes"] / 2**30:.1f} GB, reused (inputs unchanged)'); return
        nsp.rmtree(kf)
        man = datapack.build(dst, profile=self.ap, version=self.pkg_ver, display=self.display, patched=self.patched, romfs=self.game / 'RomFS', shaders=self.dmsv,
                             aoc=self.aoc, sysdata=self.sysdata, language=self.lang, package=self.package, env=env, settings=TOUCH_SETTINGS if self.o.touch else None,
                             files=files, profile_h=getattr(self, 'profile_h', None), progress=lambda what: PROG.set(step=f'linking {what}'))
        self.data_path = dst; self.result['data'] = str(dst)
        kf.write_text(f'{key}\n')
        PROG.end(f'{man["files"]:,} files, {man["bytes"] / 2**30:.1f} GB')

    def button_font(self):
        """The stand-in for the system's Nintendo extension shared font: the controller-button icons in game text (U+E0E0 = A; Super Mario Bros. Wonder's menus showed '?' without it), which
        the host serves for shared-font type 5 (hle_sdk16.c, DM_SHARED_FONT_EXT). make_ext_font.py draws it, as the Mac and iOS builds do, made again when the tool or the letters change.
        Returns (env.txt rows, pack files); none without fontTools or a letter font, and the icons draw as '?'"""
        letters = next((Path(p) for p in LETTER_FONTS if Path(p).is_file()), None)
        try: import fontTools   # noqa: F401 (make_ext_font.py runs with this Python)
        except ImportError: letters, why = None, 'no fontTools (pip install fonttools)'
        else: why = 'no bold system font for the letters'
        if not letters: say(f'[RED] {why}: the button icons in the game\'s text draw as "?"'); return [], {}
        d = self.aw / 'font'; ttf, kf = d / 'nintendo_ext.ttf', d / 'nintendo_ext.key'
        key = nsp.fingerprint(('files', [DM / 'tools/make_ext_font.py', letters]))
        if not (ttf.is_file() and nsp.reused(kf, key) is not None):
            nsp.rmtree(kf); d.mkdir(parents=True, exist_ok=True)
            nsp.run([PY, DM / 'tools/make_ext_font.py', ttf, letters], self.logs / 'make_ext_font.log', env=self.env)
            kf.write_text(f'{key}\n')
        return [f'DM_SHARED_FONT_EXT={datapack.files_folder(self.package)}/nintendo_ext.ttf'], {'nintendo_ext.ttf': ttf}

    # ---- install (optional) ----
    def install(self):
        install.install(self.apk_path, self.data_path, self.tools['adb'], self.o.device or self.cfg.get('device'), replace_signer=self.o.replace_signer,
                        romfs_at=self.o.romfs_at, romfs_push=self.o.romfs_push)


def emit_result(r):   # the last JSON event of a port (the GUI's done screen); a summary line in the other modes
    if PROG.mode == 'json': PROG._json({'ev': 'result', **r})
